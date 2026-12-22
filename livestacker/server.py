"""Web server: static preview page + a websocket that streams the live preview
and receives stretch-control updates.

The stack itself is shared, but the *display* settings (stretch, SCNR,
luminance blend) belong to each connected browser: every websocket carries its
own `StretchParams`, and each is sent a preview rendered with its own settings.

Whoever signs in with the optional *host* password is the host. The server keeps
the host's latest settings (the "host's view") and tells every browser what they
are; a browser only takes them on when its user asks.

Layout of moving parts:

    source thread ─► frame queue ─► frame worker ─► Pipeline (stack)
                                                       │
    websocket in ─► settings ─► render thread ─────────┤  (reads the latest stack)
                                      │                │
                   asyncio loop ◄── threadsafe send ◄──┘
                         │
                         └─► websocket clients

Frames and renders run on separate threads so a slider move is answered
immediately even while a backlog of subs (a catch-up, a fast replay) is being
stacked.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import http.server
import json
import logging
import queue
import re
import secrets
import socket
import sys
import threading
import time
from dataclasses import replace
from http.cookies import SimpleCookie
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import websockets

from . import calibration
from .calibration import Calibrator
from .config import StackConfig, StretchParams
from .fitsframe import load_frame
from .pipeline import Pipeline

log = logging.getLogger("livestacker.server")

WEB_ROOT = Path(__file__).resolve().parent / "web"
STALLED_BYTES = 32 * 1024 * 1024      # unsent data after which a browser is skipped
# the browser-tab / home-screen icons. Served without a login, so the login page
# can show them too (they are the only files that are)
ICONS = {
    "/favicon.ico": ("favicon.ico", "image/x-icon"),
    "/apple-touch-icon.png": ("apple-touch-icon.png", "image/png"),
    "/apple-touch-icon-precomposed.png": ("apple-touch-icon.png", "image/png"),
}
SESSION_COOKIE = "ls_session"
HOST_COOKIE = "ls_host"               # marks the host's browser
SESSION_HOURS = 24                    # how long a login lasts
LOGIN_MAX_FAILS = 5                   # wrong passwords in a row before a lockout
LOGIN_LOCKOUT_S = 30                  # first lockout; each further one doubles it...
LOGIN_LOCKOUT_MAX_S = 3600            # ...up to this
# tunnel hosts that are https-only: a login cookie for them is always marked Secure
HTTPS_ONLY_SUFFIXES = (".lhr.life", ".localhost.run")
HTTP_TIMEOUT_S = 10                   # drop a connection that sends nothing for this long
MAX_VIEWERS = 16                      # simultaneous live browsers (the default; settable)
VIEWERS_LIMITS = (1, 500)             # the range the limit may be set to
# Web connections allowed on top of the live viewers' own (each one holds a
# connection open): page loads, logins, downloads. The total follows the viewer limit.
HTTP_EXTRA_CONNECTIONS = 48
SNAPSHOTS_AT_ONCE = 2                 # full-size PNG renders / downloads at a time


def params_from_query(query: str) -> StretchParams:
    """Build display settings from a URL query string (used by /snapshot.png so
    a download matches what *that* browser is showing). Unknown / malformed
    values fall back to the defaults."""
    raw = {k: v[-1] for k, v in parse_qs(query).items()}
    data: dict = {}
    for key, default in StretchParams().to_json().items():
        if key not in raw:
            continue
        if isinstance(default, bool):
            data[key] = raw[key].lower() in ("1", "true", "yes", "on")
        else:
            try:
                data[key] = float(raw[key])
            except ValueError:
                pass
    return StretchParams.from_json(data)


class _WebServer(http.server.ThreadingHTTPServer):
    """The stdlib server, except that a port already in use is always an error.
    On Windows its default (SO_REUSEADDR) lets a second server bind a port that
    is taken, with no error, so ask for exclusive use there instead."""

    allow_reuse_address = sys.platform != "win32"

    def __init__(self, *args, limit=lambda: 64, **kwargs):
        self._limit = limit               # callable: the cap changes with the viewer limit
        self._active = 0
        self._active_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        # one thread per connection, so cap them: past the limit, turn people away
        # rather than let idle or hostile connections pile up without bound
        with self._active_lock:
            room = self._active < self._limit()
            if room:
                self._active += 1
        if not room:
            try:
                request.sendall(b"HTTP/1.0 503 Service Unavailable\r\n"
                                b"Retry-After: 5\r\nContent-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        super().process_request(request, client_address)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._active_lock:
                self._active -= 1

    def server_bind(self) -> None:
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET,
                                   socket.SO_EXCLUSIVEADDRUSE, 1)  # type: ignore[attr-defined]
        super().server_bind()


def _pipe(a: socket.socket, b: socket.socket) -> None:
    """Copy bytes both ways between two sockets until either side closes."""
    def pump(src, dst):
        try:
            while True:
                chunk = src.recv(65536)
                if not chunk:
                    break
                dst.sendall(chunk)
        except OSError:
            pass
        finally:
            for s in (src, dst):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    t = threading.Thread(target=pump, args=(b, a), daemon=True)
    t.start()
    pump(a, b)
    t.join(timeout=2)
    b.close()


def _params_key(p: StretchParams) -> tuple:
    return tuple(p.to_json().items())


def _view_of(p: StretchParams) -> dict:
    """The settings that make up a look, as opposed to what a browser is zoomed
    into."""
    d = p.to_json()
    d.pop("full")
    return d


def _same_view(a: StretchParams, b: StretchParams) -> bool:
    """Do two sets of settings give the same picture? Sliders that are switched
    off don't count: with Auto on, the page rewrites black point and midtones by
    itself as frames arrive, and that is not someone changing their view."""
    x, y = _view_of(a), _view_of(b)
    if a.auto and b.auto:
        for d in (x, y):
            del d["black"], d["midtones"]
    elif not a.auto and not b.auto:
        del x["strength"], y["strength"]
    return x == y


def _cookie_value(header: str, name: str) -> str | None:
    try:
        jar = SimpleCookie(header)
    except Exception:
        return None
    morsel = jar.get(name)
    return morsel.value if morsel else None


def _matches(candidate: str, secret: str) -> bool:
    # compare digests so the check takes the same time wherever it differs
    return hmac.compare_digest(hashlib.sha256(candidate.encode()).digest(),
                               hashlib.sha256(secret.encode()).digest())


class _Gate:
    """Slows down password guessing: a few wrong ones in a row lock it for a
    while. The caller holds the lock."""

    def __init__(self):
        self.fails = 0
        self.lockouts = 0                 # consecutive lockouts (each lasts longer)
        self.locked_until = 0.0

    @property
    def locked(self) -> bool:
        return time.time() < self.locked_until

    def passed(self) -> None:
        self.fails = self.lockouts = 0

    def failed(self) -> None:
        self.fails += 1
        if self.fails >= LOGIN_MAX_FAILS:
            # lock out for longer each time, so a short password can't simply
            # be ground through a few guesses at a time
            self.fails = 0
            self.lockouts += 1
            self.locked_until = time.time() + min(
                LOGIN_LOCKOUT_S * 2 ** (self.lockouts - 1), LOGIN_LOCKOUT_MAX_S)


class LiveStacker:
    def __init__(self, cfg: StackConfig, host: str, ws_port: int, web_port: int,
                 calibrator: Calibrator | None = None, password: str = "",
                 max_viewers: int | None = None, setup=None,
                 host_password: str = ""):
        self.cfg = cfg
        self._httpd = None
        # `setup()` returns the Calibrator; it runs once the server is up (building
        # masters can take a while), and subs wait in the queue until it is done
        self._setup = setup
        self.setup_error: Exception | None = None
        self.activity = ""                # what the server is busy building, if anything
        self.on_activity = None           # optional callback(text)
        self._finished: asyncio.Event | None = None
        self.max_viewers = MAX_VIEWERS
        self.set_max_viewers(MAX_VIEWERS if max_viewers is None else max_viewers)
        self.on_viewers = None            # optional callback(n): live browser count changed
        self.password = password          # "" = no password, open to anyone
        self._sessions: dict[str, float] = {}      # login cookie -> expiry time
        self._gate = _Gate()              # wrong guesses at the login page
        self.host_password = host_password        # "" = there is no host
        self._host_sessions: dict[str, float] = {}     # host cookie -> expiry time
        self._host_gate = _Gate()         # (separate: it can't lock viewers out)
        self.host_view: StretchParams | None = None    # the host's latest settings
        self._relays: dict[str, set] = {}          # login cookie -> its live sockets
        self._snapshots = threading.BoundedSemaphore(SNAPSHOTS_AT_ONCE)
        self._auth_lock = threading.Lock()
        self.host = host
        self.ws_port = ws_port
        self.web_port = web_port

        self.pipeline = Pipeline(cfg, calibrator)
        self._frames: "queue.Queue[Path]" = queue.Queue()
        self._pending = 0                  # frames submitted and not yet finished
        self._pending_lock = threading.Lock()
        self._stale = False                # frames stacked since the last recombine
        self._last_recombine_at = time.time()
        # connected browsers -> their own display settings. Mutated on the
        # event-loop thread, read by the worker threads, hence the lock.
        self._clients: dict = {}
        self._dirty: set = set()           # clients owed a fresh render
        self._clients_lock = threading.Lock()
        self._render_wake = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._last_preview_at = 0.0
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._renderer = threading.Thread(target=self._render_loop, daemon=True)
        self._stop = threading.Event()

    # -- password protection ------------------------------------------------

    def _ws_host(self) -> str:
        """Where the websocket server listens. With a password it is local only:
        the only way in from outside is the web port's /ws relay, which checks
        the login cookie — otherwise the raw port would bypass the password."""
        if self.password:
            return "127.0.0.1"
        return self.host

    def check_login(self, candidate: str) -> str:
        """The login page: 'ok', 'host' (that was the host password, which lets
        you in too), 'bad' or 'locked' (too many wrong guesses in a row)."""
        with self._auth_lock:
            if self._gate.locked:
                return "locked"
            if self.host_password and _matches(candidate, self.host_password):
                self._gate.passed()
                return "host"
            if _matches(candidate, self.password):
                self._gate.passed()
                return "ok"
            self._gate.failed()
            return "bad"

    def check_host(self, candidate: str) -> str:
        """The page's "Host sign in": 'host', 'bad' or 'locked'."""
        with self._auth_lock:
            if self._host_gate.locked:
                return "locked"
            if _matches(candidate, self.host_password):
                self._host_gate.passed()
                return "host"
            self._host_gate.failed()
            return "bad"

    def new_host_session(self) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._auth_lock:
            self._host_sessions = {
                t: e for t, e in self._host_sessions.items() if e > now}
            self._host_sessions[token] = now + SESSION_HOURS * 3600
        self._broadcast_status()          # everyone else hides "Host sign in"
        if self._loop is not None:        # ... and shows it again when this expires
            self._threadsafe(self._loop.call_later, SESSION_HOURS * 3600 + 1,
                             self._broadcast_status)
        return token

    def end_host_session(self, token: str | None) -> None:
        with self._auth_lock:
            ended = self._host_sessions.pop(token or "", None) is not None
        if ended:
            self._broadcast_status()

    def host_signed_in(self) -> bool:
        """Is anyone the host, whether or not their browser is open right now?"""
        now = time.time()
        with self._auth_lock:
            return any(expiry > now for expiry in self._host_sessions.values())

    def is_host(self, token: str | None) -> bool:
        if not self.host_password or not token:
            return False
        with self._auth_lock:
            return self._host_sessions.get(token, 0.0) > time.time()

    def new_session(self) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._auth_lock:
            self._sessions = {t: e for t, e in self._sessions.items() if e > now}
            self._sessions[token] = now + SESSION_HOURS * 3600
        return token

    def end_session(self, token: str | None) -> None:
        """Sign out: forget the login and cut its live connections."""
        if not token:
            return
        with self._auth_lock:
            self._sessions.pop(token, None)
            socks = self._relays.pop(token, set())
        for s in socks:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def track_relay(self, token: str, socks: tuple) -> None:
        with self._auth_lock:
            self._relays.setdefault(token, set()).update(socks)

    def untrack_relay(self, token: str, socks: tuple) -> None:
        with self._auth_lock:
            if token in self._relays:
                self._relays[token].difference_update(socks)

    def valid_session(self, token: str | None) -> bool:
        if not self.password:
            return True
        if not token:
            return False
        with self._auth_lock:
            return self._sessions.get(token, 0.0) > time.time()

    def set_max_viewers(self, n: int) -> None:
        """How many browsers may be connected at once. Safe to change while
        running: it applies to the next browser to connect. Browsers already
        connected are left alone even if the new limit is below their number."""
        lo, hi = VIEWERS_LIMITS
        self.max_viewers = max(lo, min(hi, int(n)))

    def _note_viewers(self, n: int) -> None:
        if self.on_viewers is not None:
            try:
                self.on_viewers(n)
            except Exception:             # a reporting problem must never touch a viewer
                pass

    def _status_json(self) -> str:
        view = self.host_view
        return json.dumps({**self.pipeline.status(), "auth": bool(self.password),
                           "activity": self.activity,
                           "host_enabled": bool(self.host_password),
                           "host_signed_in": self.host_signed_in(),
                           "host_view": _view_of(view) if view else None})

    def _set_host_view(self, params: StretchParams) -> None:
        """(event loop) The host's settings changed: tell every browser."""
        view = replace(params, full=False)
        if view == self.host_view:
            return
        self.host_view = view
        self._broadcast_text(json.dumps({"type": "host_view", "view": _view_of(view)}))

    def _set_activity(self, text: str) -> None:
        self.activity = text
        if self.on_activity is not None:
            try:
                self.on_activity(text)
            except Exception:
                pass
        self._broadcast_status()

    # -- public API used by the frame source --------------------------------

    def submit_file(self, path: Path) -> None:
        with self._pending_lock:
            self._pending += 1
        self._frames.put(Path(path))

    def _backlog(self) -> bool:
        """True while more frames are queued behind the one being handled."""
        with self._pending_lock:
            return self._pending > 1

    # -- frame worker thread -----------------------------------------------

    def _run_setup(self) -> bool:
        """Load / build the calibration. False if it can't be (the server stops)."""
        if self._setup is None:
            return True
        try:
            self.pipeline.calibrator = self._setup()
            return True
        except Exception as exc:
            self.setup_error = exc
            self._threadsafe(self._finished.set)
            return False
        finally:
            self._set_activity("")

    def _worker_loop(self) -> None:
        # (a dark library also builds its masters here, when the first sub needs one)
        calibration.on_activity = self._set_activity
        if not self._run_setup():
            return
        while not self._stop.is_set():
            try:
                path = self._frames.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._handle_frame(path)
            except Exception:
                log.exception("frame job failed (%s)", path.name)
            finally:
                with self._pending_lock:
                    self._pending -= 1

    def _handle_frame(self, path: Path) -> None:
        try:
            frame = load_frame(path)
        except Exception as exc:
            log.warning("skip %s: %s", path.name, exc)
            return
        # Don't rebuild the combined image after every sub of a backlog (catch-up,
        # fast replay) — only when the queue drains, and at least every few
        # seconds so progress stays visible.
        result = self.pipeline.ingest(frame, recombine=False)
        if result.ok:
            self._stale = True
            log.info("stacked %s  [%s]  overlap %.0f%%",
                     path.name, result.filter, result.valid_fraction * 100)
        elif result.skipped:
            log.info("%s %s", path.name, result.message)
        else:
            log.warning("rejected %s: %s", path.name, result.message)

        now = time.time()
        if self._stale and (not self._backlog()
                            or now - self._last_recombine_at >= self.cfg.backlog_refresh_s):
            self.pipeline.recombine()
            self._stale = False
            self._last_recombine_at = now
            try:
                self._push_preview()
            except Exception:
                log.exception("preview refresh failed")
        self._broadcast_status()

    # -- render thread -------------------------------------------------------

    def _render_loop(self) -> None:
        while not self._stop.is_set():
            if not self._render_wake.wait(0.5):
                continue
            self._render_wake.clear()
            try:
                self._render_dirty()
            except Exception:
                log.exception("render failed")

    # -- preview / status broadcasting ------------------------------------

    def _render_and_send(self, targets: list) -> None:
        """Render a preview for each (ws, params) pair — once per distinct set
        of settings, so browsers sharing settings share the work — and send each
        browser only its own image."""
        rendered: dict = {}
        for ws, params in targets:
            key = _params_key(params)
            if key not in rendered:
                try:
                    rendered[key] = self.pipeline.render_preview(params)
                except Exception as exc:     # one browser's settings must not
                    log.warning("render failed for a browser's settings: %s", exc)
                    rendered[key] = None     # starve the others
            if rendered[key] is not None:
                self._threadsafe(self._send_one, ws, rendered[key])

    def _push_preview(self) -> None:
        """A new frame landed: refresh every browser (throttled)."""
        now = time.time()
        if now - self._last_preview_at < self.cfg.min_preview_interval:
            return
        with self._clients_lock:
            targets = list(self._clients.items())
            self._dirty.clear()           # everyone is about to be refreshed
        if not targets:
            return
        self._last_preview_at = now
        self._render_and_send(targets)

    def _render_dirty(self) -> None:
        """A browser connected or changed its settings: refresh just those."""
        with self._clients_lock:
            targets = [(ws, self._clients[ws]) for ws in self._dirty
                       if ws in self._clients]
            self._dirty.clear()
        if targets:
            self._render_and_send(targets)

    def _mark_dirty(self, ws) -> None:
        with self._clients_lock:
            self._dirty.add(ws)
        self._render_wake.set()

    def _broadcast_status(self) -> None:
        self._threadsafe(self._broadcast_text,
                         self._status_json())

    def _threadsafe(self, fn, *args) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(fn, *args)

    @staticmethod
    def _stalled(ws) -> bool:
        """A browser that has stopped reading (background tab, bad link):
        `broadcast` never waits, so anything sent to it just piles up in memory."""
        transport = getattr(ws, "transport", None)
        return (transport is not None
                and transport.get_write_buffer_size() > STALLED_BYTES)

    def _send_one(self, ws, data: bytes) -> None:
        if not self._stalled(ws):
            websockets.broadcast([ws], data)

    def _broadcast_text(self, text: str) -> None:
        with self._clients_lock:
            clients = [c for c in self._clients if not self._stalled(c)]
        websockets.broadcast(clients, text)

    # -- websocket handler ----------------------------------------------

    async def _ws_handler(self, ws) -> None:
        with self._clients_lock:
            full = len(self._clients) >= self.max_viewers
            if not full:
                self._clients[ws] = StretchParams()  # replaced by the page's own
            total = len(self._clients)
        if full:
            await ws.close(1013, "too many viewers")  # 1013: try again later
            return
        try:
            request = getattr(ws, "request", None)     # (older websockets differ)
            headers = request.headers if request else ws.request_headers
            host_token = _cookie_value(headers.get("Cookie", ""), HOST_COOKIE)
        except Exception:
            host_token = None
        host = self.is_host(host_token)
        previous: StretchParams | None = None      # what this browser last sent
        peer = getattr(ws, "remote_address", ("?",))[0]
        log.info("client connected (%s), %d total", peer, total)
        self._note_viewers(total)
        try:
            await ws.send(self._status_json())
            await ws.send(json.dumps({"type": "you", "host": host}))
            self._mark_dirty(ws)                     # show something right away

            async for message in ws:
                if isinstance(message, bytes):
                    continue
                try:
                    data = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if data.get("type") == "params":
                    params = StretchParams.from_json(data)
                    with self._clients_lock:
                        self._clients[ws] = params
                    self._mark_dirty(ws)
                    if host and not self.is_host(host_token):  # signed out / expired
                        host = False
                        await ws.send(json.dumps({"type": "you", "host": False}))
                    if host:
                        # a change moves the host's view; merely (re)connecting
                        # doesn't, unless there is no view yet
                        if self.host_view is None or (
                                previous and not _same_view(previous, params)):
                            self._set_host_view(params)
                    previous = params
        except websockets.ConnectionClosed:
            pass
        finally:
            with self._clients_lock:
                self._clients.pop(ws, None)
                self._dirty.discard(ws)
                left = len(self._clients)
            log.info("client disconnected (%s), %d left", peer, left)
            self._note_viewers(left)

    # -- http (static + snapshot) --------------------------------------

    def _make_http_handler(self):
        stacker = self

        class Handler(http.server.BaseHTTPRequestHandler):
            server_version = "WebStacker"      # (not the Python / stdlib version)
            sys_version = ""
            timeout = HTTP_TIMEOUT_S           # a connection that goes quiet is dropped
            _csp = "default-src 'none'; frame-ancestors 'none'"

            def log_message(self, *a):  # keep stdlib server quiet
                pass

            def version_string(self) -> str:
                return self.server_version

            def end_headers(self):
                self.send_header("Content-Security-Policy", self._csp)
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cross-Origin-Opener-Policy", "same-origin")
                super().end_headers()

            # -- helpers ---------------------------------------------------

            def _https(self) -> bool:
                """Did the browser reach us over https (through a tunnel / proxy)?"""
                h = self.headers
                proto = h.get("X-Forwarded-Proto", "").split(",")[0].strip().lower()
                host = h.get("Host", "").split(":")[0].lower()
                return (proto == "https" or "proto=https" in h.get("Forwarded", "").lower()
                        or h.get("X-Forwarded-Ssl", "").lower() == "on"
                        or host.endswith(HTTPS_ONLY_SUFFIXES))

            def _cookie(self, value: str, max_age: int,
                        name: str = SESSION_COOKIE) -> str:
                c = (f"{name}={value}; HttpOnly; SameSite=Strict; "
                     f"Path=/; Max-Age={max_age}")
                return c + "; Secure" if self._https() else c

            def _session_token(self) -> str | None:
                return _cookie_value(self.headers.get("Cookie", ""), SESSION_COOKIE)

            def _host_token(self) -> str | None:
                return _cookie_value(self.headers.get("Cookie", ""), HOST_COOKIE)

            def _authorized(self) -> bool:
                return stacker.valid_session(self._session_token())

            def _page_csp(self, nonce: str) -> str:
                host = self.headers.get("Host", "")
                ws = (f" ws://{host} wss://{host}"
                      if re.fullmatch(r"[A-Za-z0-9.\-]+(:\d+)?|\[[0-9a-fA-F:]+\](:\d+)?",
                                      host) else "")
                return (f"default-src 'none'; script-src 'nonce-{nonce}'; "
                        f"style-src 'nonce-{nonce}'; img-src 'self' blob: data:; "
                        f"connect-src 'self'{ws}; form-action 'self'; "
                        "base-uri 'none'; frame-ancestors 'none'")

            def _send_html(self, name: str, status: int = 200, **fill: str):
                nonce = secrets.token_urlsafe(16)
                html = (WEB_ROOT / name).read_text(encoding="utf-8")
                for key, value in fill.items():
                    html = html.replace("{{" + key + "}}", value)
                html = (html.replace("<script>", f'<script nonce="{nonce}">')
                            .replace("<style>", f'<style nonce="{nonce}">'))
                data = html.encode()
                self._csp = self._page_csp(nonce)
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)

            def _send_login(self, status: int = 200, message: str = ""):
                self._send_html("login.html", status, MESSAGE=(
                    f'<div class="err">{message}</div>' if message else ""))

            def _empty(self, status: int, cookies: tuple = (), **headers: str):
                self.send_response(status)
                for c in cookies:
                    self.send_header("Set-Cookie", c)
                for k, v in headers.items():
                    self.send_header(k.replace("_", "-"), v)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _relay_websocket(self):
                """Pass a websocket upgrade on the web port through to the real
                websocket server, so the page needs only one port (a tunnel or
                reverse proxy forwarding just the web port works)."""
                self.close_connection = True
                if "websocket" not in self.headers.get("Upgrade", "").lower():
                    self.send_error(426, "websocket upgrade required")
                    return
                target = stacker._ws_host()
                if target in ("", "0.0.0.0", "::"):
                    target = "127.0.0.1"
                try:
                    up = socket.create_connection((target, stacker.ws_port), timeout=5)
                except OSError:
                    self.send_error(502, "websocket server unavailable")
                    return
                up.settimeout(None)
                self.connection.settimeout(None)    # a live connection may sit idle
                head = f"GET / HTTP/1.1\r\n" + "".join(
                    f"{k}: {v}\r\n" for k, v in self.headers.items()) + "\r\n"
                up.sendall(head.encode("latin-1"))
                token = self._session_token() if stacker.password else None
                if token:
                    stacker.track_relay(token, (self.connection, up))
                try:
                    _pipe(self.connection, up)
                finally:
                    if token:
                        stacker.untrack_relay(token, (self.connection, up))

            # -- requests --------------------------------------------------

            def do_POST(self):
                path = self.path.split("?")[0]
                known = ((("/login", "/logout") if stacker.password else ())
                         + (("/host", "/host/logout") if stacker.host_password else ()))
                if path not in known:
                    self.send_error(404)
                    return
                try:
                    n = min(int(self.headers.get("Content-Length", "0")), 4096)
                except ValueError:
                    n = 0
                body = self.rfile.read(n).decode("utf-8", "replace") if n > 0 else ""

                if path in ("/logout", "/host/logout"):
                    stacker.end_host_session(self._host_token())
                    cookies = [self._cookie("", 0, HOST_COOKIE)]
                    if path == "/logout":           # signing out ends both
                        stacker.end_session(self._session_token())
                        cookies.append(self._cookie("", 0))
                    self._empty(204, cookies=tuple(cookies))
                    return

                form = parse_qs(body, keep_blank_values=True)
                password = form.get("password", [""])[-1]
                life = SESSION_HOURS * 3600
                if path == "/host":                 # from the page itself
                    if not self._authorized():
                        self.send_error(401)
                        return
                    result = stacker.check_host(password)
                    if result == "host":
                        stacker.end_host_session(self._host_token())
                        self._empty(204, cookies=(self._cookie(
                            stacker.new_host_session(), life, HOST_COOKIE),))
                    else:
                        self._empty(429 if result == "locked" else 403)
                    return

                result = stacker.check_login(password)
                if result in ("ok", "host"):
                    cookies = [self._cookie(stacker.new_session(), life)]
                    if result == "host":
                        stacker.end_host_session(self._host_token())
                        cookies.append(self._cookie(
                            stacker.new_host_session(), life, HOST_COOKIE))
                    self._empty(303, cookies=tuple(cookies), Location="/")
                elif result == "locked":
                    self._send_login(429, "Too many attempts. Try again later.")
                else:
                    self._send_login(401, "Incorrect password.")

            def do_HEAD(self):
                if not self._authorized():
                    self.send_error(401)
                else:
                    self.send_error(405, "use GET")

            def _send_icon(self, name: str, content_type: str):
                data = (WEB_ROOT / name).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path in ICONS:
                    self._send_icon(*ICONS[path])
                    return
                if not self._authorized():
                    if path in ("/", "/index.html", "/login"):
                        self._send_login()
                    elif path == "/ws":
                        # a websocket client wants a plain HTTP/1.1 refusal
                        self.close_connection = True
                        self.wfile.write(b"HTTP/1.1 401 Unauthorized\r\n"
                                         b"Content-Length: 0\r\n"
                                         b"Connection: close\r\n\r\n")
                    else:
                        self.send_error(401)
                    return
                if path == "/login":                  # already signed in
                    self._empty(303, Location="/")
                elif path == "/ws":
                    self._relay_websocket()
                elif path.startswith("/snapshot"):
                    self._snapshot()
                elif path in ("/", "/index.html"):
                    self._send_html("index.html")
                else:
                    self.send_error(404)              # nothing else is served

            def _snapshot(self):
                # a full-size PNG is expensive to make and to hold: only a couple
                # at once, so a burst of requests can't use up the machine
                if not stacker._snapshots.acquire(blocking=False):
                    self._empty(503, Retry_After="5")
                    return
                try:
                    # the page puts its own display settings in the query string
                    png = stacker.pipeline.snapshot_png(
                        params_from_query(urlparse(self.path).query))
                    if png is None:
                        self.send_error(503, "no image yet")
                        return
                    self.connection.settimeout(300)    # a big file over a slow link
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(png)
                finally:
                    stacker._snapshots.release()

        return Handler

    def bind(self) -> None:
        """Claim the web and websocket ports now, so a port that is already in use
        (another stacker, usually) stops us straight away with a clear message
        instead of leaving a half-working server beside it. Raises OSError."""
        if getattr(self, "_httpd", None) is not None:
            return
        try:
            self._httpd = _WebServer(
                (self.host, self.web_port), self._make_http_handler(),
                limit=lambda: self.max_viewers + HTTP_EXTRA_CONNECTIONS)
        except OSError as exc:
            raise OSError(f"web port {self.web_port} is not available ({exc.strerror})"
                          f" — is another stacker already running?") from exc
        probe = socket.socket()
        if sys.platform != "win32":
            # the real websocket server binds with SO_REUSEADDR (asyncio does, on
            # POSIX): without it, the leftover of a session that just ended would
            # look like "port in use" for a minute and refuse a perfectly good restart
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((self._ws_host(), self.ws_port))
        except OSError as exc:
            self._httpd.server_close()
            self._httpd = None
            raise OSError(f"websocket port {self.ws_port} is not available "
                          f"({exc.strerror}) — is another stacker already running?"
                          ) from exc
        finally:
            probe.close()

    def _serve_http(self) -> None:
        log.info("web UI at http://%s:%d/", self.host or "localhost", self.web_port)
        self._httpd.serve_forever()

    # -- lifecycle -----------------------------------------------------

    async def run(self) -> None:
        self.bind()           # (a no-op when main() already did)
        self._loop = asyncio.get_running_loop()
        self._finished = asyncio.Event()
        self._worker.start()
        self._renderer.start()
        threading.Thread(target=self._serve_http, daemon=True).start()

        # the page only ever sends small JSON settings messages
        async with websockets.serve(self._ws_handler, self._ws_host(), self.ws_port,
                                    max_size=64 * 1024):
            log.info("websocket on ws://%s:%d", self.host or "localhost",
                     self.ws_port)
            await self._finished.wait()    # forever, unless setup fails

    def shutdown(self) -> None:
        self._stop.set()
        self._render_wake.set()
