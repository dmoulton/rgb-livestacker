"""The host password, and the host's view that other browsers can copy."""

import asyncio
import json
import socket
import threading
import time
from urllib.parse import urlencode

from websockets.sync.client import connect

from livestacker.config import StretchParams
from livestacker.server import HOST_COOKIE, LOGIN_MAX_FAILS, LiveStacker, _same_view
from tests.test_password import CFG, _http
from tests.test_server_clients import _free_port, _star_frame


def _server(password="", host_password="boss"):
    ws_port, web_port = _free_port(), _free_port()
    stacker = LiveStacker(CFG, "127.0.0.1", ws_port, web_port, password=password,
                          host_password=host_password)
    for seed in range(3):
        stacker.pipeline.ingest(_star_frame(seed))
    threading.Thread(target=lambda: asyncio.run(stacker.run()), daemon=True).start()
    for port in (ws_port, web_port):
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.1).close()
                break
            except OSError:
                time.sleep(0.05)
    return stacker, web_port


def _post(port, path, password=None, cookie=None):
    body = None if password is None else urlencode({"password": password})
    status, headers, _ = _http(port, "POST", path, body, cookie=cookie)
    return status, headers.get("Set-Cookie", "")


def _host_cookie(port):
    status, cookie = _post(port, "/host", "boss")
    assert status == 204 and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    return cookie.split(";")[0]


class _Browser:
    def __init__(self, port, cookie=None):
        self.ws = connect(f"ws://127.0.0.1:{port}/ws", max_size=None,
                          additional_headers={"Cookie": cookie} if cookie else None).__enter__()
        self.status = self.next("status")
        self.host = self.next("you")["host"]

    def next(self, kind, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            msg = self.ws.recv(timeout=end - time.time())
            if isinstance(msg, str) and json.loads(msg)["type"] == kind:
                return json.loads(msg)
        raise AssertionError(f"no {kind} message")

    def send(self, **settings):
        self.ws.send(json.dumps({"type": "params", **settings}))


def _wait(check):
    for _ in range(100):
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("never happened")


def test_only_the_host_password_makes_a_host():
    stacker, web = _server()
    assert _post(web, "/host", "wrong") == (403, "")
    assert not _Browser(web).host
    assert not _Browser(web, f"{HOST_COOKIE}=made-up").host
    assert _Browser(web, _host_cookie(web)).host
    assert _Browser(web).status["host_enabled"] is True


def test_without_a_host_password_there_is_no_host():
    _, web = _server(host_password="")
    assert _post(web, "/host", "")[0] == 404
    assert _Browser(web).status["host_enabled"] is False


def test_the_host_view_follows_the_host_and_nobody_else():
    stacker, web = _server()
    viewer = _Browser(web)
    assert viewer.status["host_view"] is None
    viewer.send(gamma=2.0)                                  # a viewer's own settings

    cookie = _host_cookie(web)
    host = _Browser(web, cookie)
    host.send(gamma=1.2, full=True)          # first contact, no view yet: taken
    view = viewer.next("host_view")["view"]
    assert view["gamma"] == 1.2 and "full" not in view
    host.send(gamma=1.4)
    assert viewer.next("host_view")["view"]["gamma"] == 1.4
    viewer.send(gamma=0.5)
    assert _Browser(web).status["host_view"]["gamma"] == 1.4     # late joiners too

    host.ws.close()                                   # the phone goes to sleep
    assert stacker.host_view.gamma == 1.4
    second = _Browser(web, cookie)                    # stale settings, reconnecting
    second.send(gamma=1.0)
    second.send(gamma=1.0, full=True)                 # ... and only zooming
    time.sleep(0.2)
    assert stacker.host_view.gamma == 1.4
    second.send(gamma=1.1)                            # a change there does count
    _wait(lambda: stacker.host_view.gamma == 1.1)


def test_auto_redrawing_hidden_sliders_is_not_a_change():
    a = StretchParams(auto=True, black=0.01, midtones=0.002)
    assert _same_view(a, StretchParams(auto=True, black=0.02, midtones=0.003))
    assert not _same_view(a, StretchParams(auto=True, strength=0.3))
    off = StretchParams(auto=False, strength=0.1)
    assert _same_view(off, StretchParams(auto=False, strength=0.4))
    assert not _same_view(off, StretchParams(auto=False, black=0.01))


def test_signing_out_stops_the_browser_being_host():
    stacker, web = _server()
    cookie = _host_cookie(web)
    host = _Browser(web, cookie)
    host.send(gamma=1.3)
    _wait(lambda: stacker.host_view is not None)
    status, cleared = _post(web, "/host/logout", cookie=cookie)
    assert status == 204 and "Max-Age=0" in cleared
    host.send(gamma=2.2)
    assert host.next("you")["host"] is False
    assert stacker.host_view.gamma == 1.3


def test_host_guessing_is_throttled_without_locking_viewers_out():
    stacker, web = _server(password="viewers")
    cookie = _post(web, "/login", "viewers")[1].split(";")[0]
    assert _post(web, "/host", "boss")[0] == 401            # sign in to view first
    for _ in range(LOGIN_MAX_FAILS):
        assert _post(web, "/host", "nope", cookie=cookie)[0] == 403
    assert _post(web, "/host", "boss", cookie=cookie)[0] == 429
    assert _post(web, "/login", "viewers")[0] == 303


def test_the_login_page_takes_the_host_password_too():
    stacker, web = _server(password="viewers")
    assert HOST_COOKIE not in _post(web, "/login", "viewers")[1]
    import http.client
    conn = http.client.HTTPConnection("127.0.0.1", web, timeout=5)
    conn.request("POST", "/login", urlencode({"password": "boss"}),
                 {"Content-Type": "application/x-www-form-urlencoded"})
    reply = conn.getresponse()
    cookies = [c.split(";")[0] for c in reply.headers.get_all("Set-Cookie")]
    assert reply.status == 303 and len(cookies) == 2
    conn.close()
    assert _Browser(web, "; ".join(cookies)).host


def test_everyone_is_told_whether_there_is_a_host():
    stacker, web = _server()
    viewer = _Browser(web)
    assert viewer.status["host_signed_in"] is False

    first = _host_cookie(web)
    assert viewer.next("status")["host_signed_in"] is True
    assert _Browser(web).status["host_signed_in"] is True      # late joiners too

    again = _post(web, "/host", "boss", cookie=first)[1].split(";")[0]
    token = lambda cookie: cookie.split("=", 1)[1]
    assert not stacker.is_host(token(first)) and stacker.is_host(token(again))  # replaced
    _post(web, "/host/logout", cookie=again)
    _wait(lambda: not stacker.host_signed_in())
    for _ in range(5):                         # (the replacing sent a status or two)
        if viewer.next("status")["host_signed_in"] is False:
            break
    else:
        raise AssertionError("never told the host had gone")


def test_an_expired_sign_in_no_longer_counts():
    stacker, _ = _server()
    token = stacker.new_host_session()
    assert stacker.host_signed_in()
    stacker._host_sessions[token] = time.time() - 1
    assert not stacker.host_signed_in()
