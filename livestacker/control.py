"""The control service: the web page where the stacker is set up, started and
stopped, from this computer, a phone or a tablet.

    python -m livestacker --control

It stays running; the stacker is its child process. Controlling the computer is a
bigger thing than watching a picture, so it is guarded harder than the viewing
page:

* its own port (never the one a tunnel forwards), answering only addresses on the
  local network, and only when asked for by IP address, "localhost" or this
  computer's name, which a public tunnel's or a DNS-rebinding page is not;
* its own password, set at the computer itself and kept (salted and hashed) in
  control.json;
* from elsewhere, folders can only be picked inside approved places.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import hmac
import http.server
import ipaddress
import json
import logging
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .server import (ICONS, SESSION_HOURS, WEB_ROOT, _cookie_value, _Gates,
                     _WebServer)
from .session import (AWAY_LIMITS, IDLE_MARKER, LIMIT_MARKER, MESSAGE_MARKER, SETTINGS, add_folder, build_command, child_environment, lan_address, limit_of,
                      load_settings, parse_activity, parse_viewers, parse_watching, save_settings,
                      split_existing, target_names)

log = logging.getLogger("livestacker.control")

CONTROL_FILE = SETTINGS.parent / "control.json"     # password hash, browse places
DEFAULT_PORT = 8090
ADMIN_COOKIE = "ls_admin"
LOG_LINES = 1000
BODY_LIMIT = 64 * 1024
PBKDF2_ROUNDS = 200_000
LIST_LIMIT = 500                                    # entries shown for one folder
IMAGE_SUFFIXES = (".fits", ".fit", ".fts", ".cr2", ".cr3")

# what the page may change (the ports are not)
_BOOLS = ("catch_up", "hot_pixel", "sigma_clip", "skip_poor", "background", "auto_wb",
          "narrowband", "share_lan")
_CHOICES = {"mode": ("watch", "replay"), "osc_debayer": ("auto", "full", "half")}
_NUMBERS = {"interval": (float, 0.1, 30.0), "sigma_clip_kappa": (float, 1.0, 10.0),
            "preview_px": (int, 400, 8000), "max_viewers": (int, 1, 500),
            **{key: (int, *span) for key, span in AWAY_LIMITS.items()},
            **{f"crop_{edge}": (int, 0, 500)
               for edge in ("top", "bottom", "left", "right")}}
_PATHS = ("bias", "dark", "flat")
EDITABLE = (*_BOOLS, *_CHOICES, *_NUMBERS, *_PATHS, "object_name")


class Refused(Exception):
    """A request that can't be done; the message is for the user."""


def _within(path: Path, roots: list[Path]) -> bool:
    return any(path == r or r in path.parents for r in roots)


def _resolve(text: str) -> Path:
    try:
        return Path(text).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise Refused("That path can't be read.") from exc


class Controller:
    """The options, the password and the running stacker."""

    def __init__(self, settings_path: Path = SETTINGS,
                 control_path: Path = CONTROL_FILE, roots: tuple = ()):
        self.settings_path = settings_path
        self.control_path = control_path
        self.lock = threading.RLock()
        self.values, self.folders = load_settings(settings_path)
        self._settings_seen = self._mtime()
        try:
            self._secret = json.loads(control_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._secret = {}
        if roots:                                      # --browse-root: remembered
            known = self._secret.get("roots", [])
            new = [str(Path(r).expanduser().resolve()) for r in roots]
            self._secret["roots"] = known + [r for r in new if r not in known]
            self._write_control()
        self._gate = _Gates()
        self._sessions: dict[str, float] = {}
        # passwords for the stacker itself: held in memory, never saved
        self.viewer_password = ""
        self.host_password = ""
        self.message = ""          # the host's banner (JSON), kept across restarts
        self.proc: subprocess.Popen | None = None
        self.running: dict | None = None               # {"cmd", "share", "port"}
        self.exit_code: int | None = None       # set only if it stopped by itself
        self._stopping = False
        self.viewers = self.watching = 0
        self.activity = ""
        self.lines: collections.deque = collections.deque(maxlen=LOG_LINES)
        self.seq = 0

    # -- the control password ------------------------------------------

    @property
    def configured(self) -> bool:
        return bool(self._secret.get("hash"))

    def _write_control(self) -> None:
        text = json.dumps(self._secret, indent=2)
        fd = os.open(self.control_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)

    @staticmethod
    def _hash(password: str, salt: str) -> str:
        return hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt),
                                   PBKDF2_ROUNDS).hex()

    def set_password(self, password: str) -> None:
        with self.lock:
            if self.configured:
                raise Refused("A password is already set.")
            if not password:
                raise Refused("Type a password.")
            salt = secrets.token_hex(16)
            self._secret.update(salt=salt, hash=self._hash(password, salt))
            self._write_control()

    def check_password(self, candidate: str, who: str = "local") -> str:
        """'ok', 'bad' or 'locked'."""
        with self.lock:
            if self._gate.locked(who):
                return "locked"
            if self.configured and hmac.compare_digest(
                    self._hash(candidate, self._secret["salt"]), self._secret["hash"]):
                self._gate.passed(who)
                return "ok"
            self._gate.failed(who)
            return "bad"

    def new_session(self) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self.lock:
            self._sessions = {t: e for t, e in self._sessions.items() if e > now}
            self._sessions[token] = now + SESSION_HOURS * 3600
        return token

    def valid_session(self, token: str | None) -> bool:
        with self.lock:
            return bool(token) and self._sessions.get(token, 0.0) > time.time()

    def end_session(self, token: str | None) -> None:
        with self.lock:
            self._sessions.pop(token or "", None)

    # -- settings and folders ------------------------------------------

    def _mtime(self) -> float:
        try:
            return self.settings_path.stat().st_mtime
        except OSError:
            return 0.0

    def _reload(self) -> None:
        """Pick up changes made to the settings file by hand."""
        if self._mtime() != self._settings_seen:
            self.values, self.folders = load_settings(self.settings_path)
            self._settings_seen = self._mtime()

    def _save(self) -> None:
        save_settings(self.settings_path, self.values, self.folders)
        self._settings_seen = self._mtime()

    def roots(self) -> list[Path]:
        """The places a browser elsewhere may look: the home folder, any
        --browse-root, and what is already chosen."""
        found = [Path.home(), *map(Path, self._secret.get("roots", [])),
                 *map(Path, self.folders)]
        for key in _PATHS:
            text = str(self.values[key]).strip()
            if text:
                p = Path(text)
                found.append(p if p.is_dir() else p.parent)
        out: list[Path] = []
        for p in found:
            try:
                p = p.expanduser().resolve()
            except (OSError, RuntimeError):
                continue
            if p.is_dir() and not _within(p, out):
                out = [r for r in out if not _within(r, [p])] + [p]
        return out

    def _allowed(self, text: str, local: bool) -> Path:
        path = _resolve(text)
        if not local and not _within(path, self.roots()):
            raise Refused("That is outside the folders this page may use. Choose it at "
                          "the computer, or start with --browse-root.")
        if not path.exists():
            raise Refused("No such folder or file.")
        return path

    def update(self, changes: dict, local: bool) -> None:
        with self.lock:
            self._reload()
            new = {}
            for key, value in changes.items():
                if key in _BOOLS:
                    if not isinstance(value, bool):
                        raise Refused(f"{key} must be on or off.")
                elif key in _CHOICES:
                    if value not in _CHOICES[key]:
                        raise Refused(f"{key} can't be that.")
                elif key in _NUMBERS:
                    kind, lo, hi = _NUMBERS[key]
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        number = float("nan")
                    if not lo <= number <= hi:
                        raise Refused(f"{key.replace('_', ' ')} must be from "
                                      f"{lo:g} to {hi:g}.")
                    value = kind(number)
                elif key in _PATHS:
                    value = str(value).strip()
                    if value and value != self.values[key]:
                        value = str(self._allowed(value, local))
                elif key == "object_name":
                    value = "".join(c for c in str(value) if c.isprintable())[:120]
                else:
                    raise Refused(f"{key} can't be changed here.")
                new[key] = value
            self.values.update(new)
            if "object_name" in new:
                self.values["object_auto"] = False
                if not new["object_name"].strip():
                    self._autofill_object()
            self._save()
            if "max_viewers" in new:
                self._tell(f"{LIMIT_MARKER}{new['max_viewers']}\n")
            if AWAY_LIMITS.keys() & new.keys():
                self._tell(f"{IDLE_MARKER}{self.values['away_minutes']} "
                           f"{self.values['away_answer_minutes']}\n")

    def _autofill_object(self) -> None:
        """Name the target from the frames, unless the user has typed a name."""
        if str(self.values["object_name"]).strip() and not self.values["object_auto"]:
            return
        names = target_names(split_existing(self.folders)[0])
        if names:
            self.values["object_name"] = next(iter(names.values()))
            self.values["object_auto"] = True

    def add_folder(self, text: str, local: bool) -> str:
        path = self._allowed(text, local)
        if not path.is_dir():
            raise Refused("That is not a folder.")
        with self.lock:
            self._reload()
            self.folders, note = add_folder(self.folders, str(path))
            self._autofill_object()
            self._save()
        return note

    def remove_folder(self, text: str) -> None:
        with self.lock:
            self._reload()
            self.folders = [f for f in self.folders if f != text]
            self._save()

    def browse(self, text: str, local: bool) -> dict:
        """What is in a folder; "" lists the places to start from."""
        roots = self.roots()
        if not text:
            places = list(roots)
            if local and sys.platform == "win32":
                places += [Path(f"{c}:\\") for c in "CDEFGH" if Path(f"{c}:\\").is_dir()]
            elif local:
                places.append(Path("/"))
            return {"path": "", "parent": None, "files": [], "images": 0,
                    "dirs": [{"name": str(p), "path": str(p)} for p in places]}
        here = self._allowed(text, local)
        if not here.is_dir():
            here = here.parent
        dirs, files, images = [], [], 0
        try:
            with os.scandir(here) as entries:
                for entry in entries:
                    if entry.name.startswith((".", "$")):
                        continue
                    try:
                        if entry.is_dir():
                            dirs.append(entry.name)
                        elif entry.name.lower().endswith(IMAGE_SUFFIXES):
                            images += 1
                            files.append(entry.name)
                    except OSError:
                        continue
        except OSError as exc:
            raise Refused(f"Can't open that folder ({exc.strerror}).") from exc

        def listing(names):
            return [{"name": n, "path": str(here / n)}
                    for n in sorted(names, key=str.lower)[:LIST_LIMIT]]

        up = here.parent
        parent = "" if up == here or not (local or _within(up, roots)) else str(up)
        return {"path": str(here), "parent": parent, "dirs": listing(dirs),
                "files": listing(files), "images": images}

    # -- the stacker ----------------------------------------------------

    def start(self, local: bool, force: bool = False) -> dict:
        """Start the stacker. Returns {"confirm": question} when the user should
        say yes first."""
        with self.lock:
            if self.proc and self.proc.poll() is None:
                raise Refused("It is already running.")
            self._reload()
            folders, missing = split_existing(self.folders)
            if not folders:
                raise Refused("Add at least one folder that exists.")
            if self.host_password and self.host_password == self.viewer_password:
                raise Refused("The host password must differ from the viewer password, "
                              "or every viewer would be the host.")
            try:
                cmd = build_command(self.values, folders)
            except ValueError as exc:
                raise Refused(str(exc)) from exc
            if not force:
                questions = []
                if missing:
                    questions.append("These folders can't be found and will be "
                                     "skipped:\n" + "\n".join(missing))
                if len(folders) > 1:
                    names = target_names(folders)
                    if len(set(names.values())) > 1:
                        questions.append(
                            "These folders look like different targets:\n"
                            + "\n".join(f"{n}: {f}" for f, n in names.items())
                            + "\nOnly frames matching the first one will stack.")
                if not local and not self.values["share_lan"]:
                    questions.append("Sharing is off, so the viewing page will only "
                                     "open on the computer itself.")
                if questions:
                    return {"confirm": "\n\n".join(questions) + "\n\nStart anyway?"}
            self.lines.clear()
            self._log("$ " + " ".join(cmd) + "\n")
            flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            env = child_environment(os.environ, self.viewer_password, self.host_password)
            env["PYTHONIOENCODING"] = "utf-8"
            env["LIVESTACK_MESSAGE"] = self.message
            try:
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE,    # closing it stops the stacker
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    creationflags=flags,
                    env=env,
                    cwd=str(Path(__file__).resolve().parent.parent))
            except OSError as exc:
                raise Refused(f"Could not start: {exc}") from exc
            self.proc, self.exit_code, self.activity = proc, None, ""
            self.viewers = self.watching = 0
            self._stopping = False
            self.running = {"cmd": cmd, "share": bool(self.values["share_lan"]),
                            "port": int(self.values["web_port"])}
        threading.Thread(target=self._read, args=(proc,), daemon=True).start()
        return {"ok": True}

    def _log(self, line: str) -> None:
        with self.lock:
            self.seq += 1
            self.lines.append((self.seq, line.rstrip("\n")))

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            activity, viewers = parse_activity(line), parse_viewers(line)
            if line.startswith(MESSAGE_MARKER):
                self.message = line[len(MESSAGE_MARKER):].strip()
            elif activity is not None:
                self.activity = activity
            elif viewers is not None:
                self.viewers = viewers
                self.watching = parse_watching(line) or 0
            else:
                self._log(line)
        code = proc.wait()
        with self.lock:
            if self.proc is proc:
                # being stopped ends it with a signal: that is not a failure
                self.proc, self.running = None, None
                self.exit_code = None if self._stopping else code
                self.viewers, self.watching, self.activity = 0, 0, ""

    def _tell(self, line: str) -> None:
        proc = self.proc
        if proc and proc.poll() is None:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except (OSError, ValueError):
                pass

    def stop(self) -> None:
        proc = self.proc
        if proc and proc.poll() is None:
            self._stopping = True
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()

    def _restart_needed(self) -> bool:
        """Have options changed that only the next start will pick up?"""
        if not self.running:
            return False
        try:
            now = build_command(self.values, split_existing(self.folders)[0])
        except ValueError:
            return False

        def fixed(cmd):                      # these change live
            for flag in ("--max-viewers", "--away-minutes", "--away-answer-minutes"):
                i = cmd.index(flag)
                cmd = cmd[:i] + cmd[i + 2:]
            return cmd

        return fixed(now) != fixed(self.running["cmd"])

    def state(self, since: int = 0) -> dict:
        with self.lock:
            self._reload()
            running = self.proc is not None
            share = self.running["share"] if running else bool(self.values["share_lan"])
            port = self.running["port"] if running else int(self.values["web_port"])
            address = lan_address() if share else None
            return {
                "running": running,
                "exit_code": self.exit_code,
                "activity": self.activity,
                "viewers": self.viewers, "watching": self.watching,
                "max_viewers": limit_of(self.values["max_viewers"]),
                "restart_needed": self._restart_needed(),
                "settings": {k: self.values[k] for k in EDITABLE},
                "folders": [{"path": f, "exists": Path(f).is_dir()} for f in self.folders],
                "web_port": port,
                "shared": share,
                "address": f"http://{address}:{port}" if address else "",
                "viewer_password": bool(self.viewer_password),
                "host_password": bool(self.host_password),
                "log": [line for seq, line in self.lines if seq > since],
                "seq": self.seq,
            }

    def set_passwords(self, changes: dict) -> None:
        with self.lock:
            viewer = str(changes.get("viewer", self.viewer_password))
            host = str(changes.get("host", self.host_password))
            if host and host == viewer:
                raise Refused("The host password must differ from the viewer password, "
                              "or every viewer would be the host.")
            self.viewer_password, self.host_password = viewer, host


# -- the web side ---------------------------------------------------------

def _peer_is_loopback(address: str) -> bool:
    return ipaddress.ip_address(address).is_loopback


def _peer_is_local_network(address: str) -> bool:
    return not ipaddress.ip_address(address).is_global


def _host_is_ours(header: str) -> bool:
    """Was this asked for by IP address, "localhost" or the computer's name? A
    public tunnel, or a web page that points its own name at us, is not."""
    host = header.strip().lower()
    if host.startswith("["):
        host = host[1:].partition("]")[0]
    else:
        host = host.partition(":")[0]
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        pass
    name = socket.gethostname().lower()
    short = name.partition(".")[0]
    return host in ("localhost", name, short, f"{short}.local")


def make_handler(controller: Controller):

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "WebStacker"
        sys_version = ""
        timeout = 10
        _csp = "default-src 'none'; frame-ancestors 'none'"

        def log_message(self, *a):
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

        def _send(self, status: int, data: bytes, content_type: str,
                  cache: str = "no-store", cookie: str | None = None):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: int, payload: dict, cookie: str | None = None):
            self._send(status, json.dumps(payload).encode(), "application/json",
                       cookie=cookie)

        def _admit(self) -> bool:
            if (_peer_is_local_network(self.client_address[0])
                    and _host_is_ours(self.headers.get("Host", ""))):
                return True
            self._json(403, {"error": "The control page is only for the local network."})
            return False

        def _local(self) -> bool:
            """At the computer itself."""
            return _peer_is_loopback(self.client_address[0])

        def _token(self) -> str | None:
            return _cookie_value(self.headers.get("Cookie", ""), ADMIN_COOKIE)

        def _cookie(self, value: str, max_age: int) -> str:
            return (f"{ADMIN_COOKIE}={value}; HttpOnly; SameSite=Strict; Path=/; "
                    f"Max-Age={max_age}")

        def _page(self):
            nonce = secrets.token_urlsafe(16)
            html = (WEB_ROOT / "control.html").read_text(encoding="utf-8")
            html = (html.replace("<script>", f'<script nonce="{nonce}">')
                        .replace("<style>", f'<style nonce="{nonce}">'))
            self._csp = (f"default-src 'none'; script-src 'nonce-{nonce}'; "
                         f"style-src 'nonce-{nonce}'; img-src 'self'; "
                         "connect-src 'self'; form-action 'self'; base-uri 'none'; "
                         "frame-ancestors 'none'")
            self._send(200, html.encode(), "text/html; charset=utf-8")

        def do_GET(self):
            if not self._admit():
                return
            url = urlparse(self.path)
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            if url.path in ICONS:
                name, content_type = ICONS[url.path]
                self._send(200, (WEB_ROOT / name).read_bytes(), content_type,
                           "public, max-age=86400")
            elif url.path in ("/", "/index.html"):
                self._page()
            elif url.path == "/api/me":
                self._json(200, {"configured": controller.configured,
                                 "signed_in": controller.valid_session(self._token()),
                                 "local": self._local()})
            elif url.path not in ("/api/state", "/api/browse"):
                self._json(404, {"error": "Not found."})
            elif not controller.valid_session(self._token()):
                self._json(401, {"error": "Sign in first."})
            else:
                try:
                    if url.path == "/api/state":
                        since = query.get("since", "0")
                        self._json(200, controller.state(
                            int(since) if since.isdigit() else 0))
                    else:
                        self._json(200, controller.browse(query.get("path", ""),
                                                          self._local()))
                except Refused as exc:
                    self._json(400, {"error": str(exc)})

        def do_POST(self):
            if not self._admit():
                return
            # only our own page: another site can't send JSON here unasked
            origin = self.headers.get("Origin")
            if (self.headers.get("Content-Type", "").split(";")[0] != "application/json"
                    or (origin and urlparse(origin).netloc != self.headers.get("Host"))):
                self._json(403, {"error": "Refused."})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 <= n <= BODY_LIMIT:
                    raise ValueError
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError
            except (ValueError, UnicodeDecodeError):
                self._json(400, {"error": "Bad request."})
                return
            try:
                self._do(urlparse(self.path).path, body)
            except Refused as exc:
                self._json(400, {"error": str(exc)})

        def _do(self, path: str, body: dict):
            life = SESSION_HOURS * 3600
            if path == "/api/setup":
                if not self._local():
                    self._json(403, {"error": "Set the password at the computer itself."})
                    return
                controller.set_password(str(body.get("password", "")))
                self._json(200, {"ok": True},
                           self._cookie(controller.new_session(), life))
            elif path == "/api/login":
                result = controller.check_password(str(body.get("password", "")),
                                                   self.client_address[0])
                if result == "ok":
                    self._json(200, {"ok": True},
                               self._cookie(controller.new_session(), life))
                elif result == "locked":
                    self._json(429, {"error": "Too many attempts. Try again later."})
                else:
                    self._json(403, {"error": "Incorrect password."})
            elif not controller.valid_session(self._token()):
                self._json(401, {"error": "Sign in first."})
            elif path == "/api/logout":
                controller.end_session(self._token())
                self._json(200, {"ok": True}, self._cookie("", 0))
            elif path == "/api/settings":
                controller.update(body, self._local())
                self._json(200, {"ok": True})
            elif path == "/api/folders":
                if "add" in body:
                    note = controller.add_folder(str(body["add"]), self._local())
                    self._json(200, {"ok": True, "note": note})
                else:
                    controller.remove_folder(str(body.get("remove", "")))
                    self._json(200, {"ok": True})
            elif path == "/api/passwords":
                controller.set_passwords(body)
                self._json(200, {"ok": True})
            elif path == "/api/start":
                self._json(200, controller.start(self._local(),
                                                 force=body.get("force") is True))
            elif path == "/api/stop":
                controller.stop()
                self._json(200, {"ok": True})
            else:
                self._json(404, {"error": "Not found."})

    return Handler


def make_server(controller: Controller, port: int) -> _WebServer:
    return _WebServer(("0.0.0.0", port), make_handler(controller), limit=lambda: 32)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="livestacker --control",
                                description="Run the web control page.")
    p.add_argument("--control-port", type=int, default=DEFAULT_PORT)
    p.add_argument("--browse-root", action="append", default=[], metavar="DIR",
                   help="another place phones may pick folders from (remembered; "
                        "repeatable). Your home folder is always one.")
    p.add_argument("--no-browser", action="store_true",
                   help="don't open the page on this computer")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")

    controller = Controller(roots=tuple(args.browse_root))
    ports = (int(controller.values["web_port"]), int(controller.values["ws_port"]))
    if args.control_port in ports:
        print("error: the control port must differ from the stacker's ports "
              f"({ports[0]}, {ports[1]}).", file=sys.stderr)
        return 2
    try:
        httpd = make_server(controller, args.control_port)
    except OSError as exc:
        print(f"error: port {args.control_port} is not available ({exc.strerror}) — is "
              "the control service already running?", file=sys.stderr)
        return 2

    here = f"http://localhost:{args.control_port}/"
    address = lan_address()
    print(f"Control page on this computer: {here}")
    if not controller.configured:
        print("Open it here first to set a password; phones are let in after that.")
    elif address:
        print(f"On your phone: http://{address}:{args.control_port}/")
    print("Leave this running. Ctrl-C stops it, and the stacker with it.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (here,)).start()

    def quit_(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, quit_)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        httpd.server_close()
    return 0
