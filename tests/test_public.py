"""Being on a public network: lockouts per visitor, one live view per person,
and limits on what one viewer can make the computer do."""

import json
import time
from urllib.parse import urlencode

import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from livestacker.server import (GATE_TOTAL_FAILS, LOGIN_MAX_FAILS,
                                VIEWS_PER_TUNNEL_ADDRESS, _Gates, _same_origin,
                                _visitor_address)
from tests.test_host_view import _server
from tests.test_password import _http


def _host_try(web, password, **headers):
    return _http(web, "POST", "/host", urlencode({"password": password}),
                 headers=headers)[0]


def _ws(port, path="/ws", origin=None, **headers):
    return connect(f"ws://127.0.0.1:{port}{path}", max_size=None, origin=origin,
                   additional_headers={k.replace("_", "-"): v for k, v in headers.items()})


def _closed_with(ws) -> int:
    """Read until the server closes the connection; its close code."""
    with pytest.raises(ConnectionClosed) as info:
        for _ in range(50):
            ws.recv(timeout=5)
    return info.value.rcvd.code


def _open(ws) -> bool:
    ws.ping().wait(5)
    time.sleep(0.2)
    try:
        while True:
            ws.recv(timeout=0.2)
    except TimeoutError:
        return True
    except ConnectionClosed:
        return False


def test_who_someone_is():
    cf = {"CF-Connecting-IP": "203.0.113.9"}
    assert _visitor_address("127.0.0.1", cf) == ("tunnel", "203.0.113.9")
    assert _visitor_address("192.168.8.30", cf) == ("lan", "192.168.8.30")  # can't claim
    assert _visitor_address("127.0.0.1", {}) == ("local", "local")
    assert _visitor_address("127.0.0.1", {"CF-Connecting-IP": "junk"}) == ("local", "local")
    six = {"CF-Connecting-IP": "2001:db8:1:2:aaaa::1"}
    assert _visitor_address("127.0.0.1", six) == ("tunnel", "2001:db8:1:2::/64")


def test_the_viewer_password_does_not_buy_more_host_guesses():
    stacker, _ = _server(password="viewers")
    results = []
    for i in range(LOGIN_MAX_FAILS):
        results += [stacker.check_login(f"guess{i}"), stacker.check_login("viewers")]
    assert results[-1] == "locked"


def test_a_strangers_wrong_guesses_lock_out_only_the_stranger():
    _, web = _server()                              # no viewer password: a star party
    stranger = {"CF-Connecting-IP": "203.0.113.9"}
    for _ in range(LOGIN_MAX_FAILS):
        assert _host_try(web, "nope", **stranger) == 403
    assert _host_try(web, "boss", **stranger) == 429
    assert _host_try(web, "boss", **{"CF-Connecting-IP": "198.51.100.4"}) == 204


def test_guessing_from_many_addresses_pauses_everyone_briefly():
    gates = _Gates()
    for i in range(GATE_TOTAL_FAILS):
        gates.failed(f"10.0.{i}.1")
    assert gates.locked("never-seen")
    assert 0 < gates.paused_until - time.time() <= 60


def test_one_live_view_per_browser_and_the_newest_wins():
    _, web = _server()
    with _ws(web, Cookie="ls_visitor=aaa") as first, _ws(web, Cookie="ls_visitor=bbb") as other:
        assert _open(first) and _open(other)
        with _ws(web, Cookie="ls_visitor=aaa") as second:
            assert _closed_with(first) == 4001
            assert _open(second) and _open(other)


def test_on_the_local_network_it_is_one_per_device():
    stacker, _ = _server()
    lan = dict(X_LS_Via="lan", X_LS_Address="192.168.8.30")    # as the relay would
    with _ws(stacker.ws_port, "/", Cookie="ls_visitor=safari", **lan) as first:
        assert _open(first)
        with _ws(stacker.ws_port, "/", Cookie="ls_visitor=chrome", **lan) as second:
            assert _closed_with(first) == 4001 and _open(second)


def test_a_shared_tunnel_address_gets_a_few_views():
    _, web = _server()
    views = [_ws(web, Cookie=f"ls_visitor=v{i}", CF_Connecting_IP="203.0.113.9").__enter__()
             for i in range(VIEWS_PER_TUNNEL_ADDRESS)]
    try:
        assert all(_open(v) for v in views)
        with _ws(web, Cookie="ls_visitor=extra", CF_Connecting_IP="203.0.113.9") as extra:
            assert _closed_with(extra) == 4002
    finally:
        for v in views:
            v.close()


def test_a_browser_cannot_claim_who_it_is():
    _, web = _server()
    claim = dict(X_LS_Via="lan", X_LS_Address="192.168.8.30")
    with _ws(web, **claim) as first, _ws(web, **claim) as second:
        assert _open(first) and _open(second)       # the claim was thrown away


def test_other_websites_cannot_open_the_live_connection():
    _, web = _server()
    with pytest.raises(InvalidStatus) as info:
        _ws(web, origin="https://evil.example")
    assert info.value.response.status_code == 403
    with _ws(web, origin=f"http://127.0.0.1:{web}") as ours:
        assert _open(ours)
    assert _same_origin("https://x.trycloudflare.com", "x.trycloudflare.com:443")
    assert not _same_origin("null", "x.trycloudflare.com")


def test_the_page_names_each_browser():
    _, web = _server()
    cookie = _http(web, "GET", "/")[1]["Set-Cookie"]
    assert cookie.startswith("ls_visitor=") and "HttpOnly" in cookie
    again = _http(web, "GET", "/", cookie=cookie.split(";")[0])[1]
    assert "Set-Cookie" not in again


def test_one_viewer_cannot_keep_the_renderer_busy(monkeypatch):
    stacker, web = _server()
    drawn = []
    monkeypatch.setattr(stacker.pipeline, "render_preview",
                        lambda p: drawn.append(p.gamma) or b"jpeg")
    with _ws(web) as ws:
        started = time.time()
        for i in range(200):
            ws.send(json.dumps({"type": "params", "gamma": 1 + i / 1000}))
            time.sleep(0.005)
        flood = time.time() - started
        time.sleep(0.5)
    assert len(drawn) <= flood / 0.15 + 3           # not one for each of the 200
    assert drawn[-1] == pytest.approx(1.199)        # the last setting still arrives


def test_one_download_at_a_time_each():
    stacker, web = _server()
    stacker._downloading.add("browser:aaa")
    assert _http(web, "GET", "/snapshot.png", cookie="ls_visitor=aaa")[0] == 503
    assert _http(web, "GET", "/snapshot.png", cookie="ls_visitor=bbb")[0] == 200
    assert stacker._downloading == {"browser:aaa"}           # bbb's was let go
