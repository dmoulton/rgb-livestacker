""""Are you watching?": pages that go off screen are sent no pictures, asked
after a while, and disconnected if nobody says yes."""

import json
import time

import pytest
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from livestacker import server
from livestacker.__main__ import apply_launcher_command, build_parser
from livestacker.session import (DEFAULTS, build_command, parse_viewers,
                                 parse_watching)
from tests.test_host_view import _server


@pytest.fixture
def quick(monkeypatch):
    """Ten minutes and two minutes are too long to wait for."""
    monkeypatch.setattr(server, "IDLE_ASK_S", 1.0)
    monkeypatch.setattr(server, "IDLE_ANSWER_S", 1.0)


def _ws(web):
    return connect(f"ws://127.0.0.1:{web}/ws", max_size=None)


def _say(ws, **message):
    ws.send(json.dumps(message))


def _listen(ws, seconds):
    """(message types in order, images, close code) over the next `seconds`."""
    kinds, images, end = [], 0, time.time() + seconds
    try:
        while time.time() < end:
            m = ws.recv(timeout=max(0.01, end - time.time()))
            if isinstance(m, bytes):
                images += 1
            else:
                kinds.append(json.loads(m)["type"])
    except TimeoutError:
        pass
    except ConnectionClosed as exc:
        return kinds, images, exc.rcvd.code
    return kinds, images, None


def _until(ws, kind, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        m = ws.recv(timeout=end - time.time())
        if isinstance(m, str) and json.loads(m)["type"] == kind:
            return json.loads(m)
    raise AssertionError(f"no {kind}")


def test_a_hidden_page_is_asked_and_then_disconnected(quick):
    stacker, web = _server()
    with _ws(web) as ws:
        _listen(ws, 0.3)
        hidden_at = time.time()
        _say(ws, type="visibility", hidden=True)
        assert _until(ws, "are_you_watching")["seconds"] == 1.0
        assert time.time() - hidden_at >= 0.95
        assert _listen(ws, 4)[2] == 4003
    assert stacker.watching() == 0 and not stacker._clients and not stacker._answer_by


def test_saying_yes_keeps_the_connection_and_starts_the_clock_again(quick):
    _, web = _server()
    with _ws(web) as ws:
        _say(ws, type="visibility", hidden=True)
        _until(ws, "are_you_watching")
        _say(ws, type="visibility", hidden=False)      # came back...
        _say(ws, type="watching")                      # ...and pressed Yes
        kinds, _, closed = _listen(ws, 2.5)
        assert closed is None and "are_you_watching" not in kinds


def test_coming_back_is_not_an_answer(quick):
    _, web = _server()
    with _ws(web) as ws:
        _say(ws, type="visibility", hidden=True)
        _until(ws, "are_you_watching")
        _say(ws, type="visibility", hidden=False)
        assert _listen(ws, 4)[2] == 4003


def test_a_page_on_screen_is_never_asked(quick):
    _, web = _server()
    with _ws(web) as ws:
        kinds, _, closed = _listen(ws, 2.5)
        assert closed is None and "are_you_watching" not in kinds


def test_no_pictures_while_hidden_and_one_on_return():
    stacker, web = _server()
    with _ws(web) as ws:
        assert _listen(ws, 1)[1] >= 1
        _say(ws, type="visibility", hidden=True)
        time.sleep(0.2)
        _say(ws, type="params", gamma=1.5)             # nothing is drawn for it...
        stacker._last_preview_at = 0
        stacker._push_preview()                        # ...nor for a new frame
        assert _listen(ws, 1)[1] == 0
        _say(ws, type="visibility", hidden=False)
        assert _listen(ws, 1)[1] == 1


def test_the_times_default_to_five_minutes_and_reach_the_server():
    stacker, _ = _server()
    assert (stacker.idle_ask_s, stacker.idle_answer_s) == (300, 300)
    cmd = build_command(dict(DEFAULTS, away_minutes=12, away_answer_minutes=3), ["/x"])
    args = build_parser().parse_args(cmd[3:])          # (after python -m livestacker)
    assert (args.away_minutes, args.away_answer_minutes) == (12, 3)
    with pytest.raises(ValueError):
        build_command(dict(DEFAULTS, away_minutes=0), ["/x"])


def test_the_times_can_be_changed_while_running():
    stacker, _ = _server()
    apply_launcher_command(stacker, "@@away 2 3\n")
    assert (stacker.idle_ask_s, stacker.idle_answer_s) == (120, 180)
    for junk in ("@@away\n", "@@away 1\n", "@@away a b\n"):
        apply_launcher_command(stacker, junk)
    assert (stacker.idle_ask_s, stacker.idle_answer_s) == (120, 180)


def test_who_is_watching_is_counted():
    stacker, web = _server()
    lines = []
    stacker.on_viewers = lambda n: lines.append(f"@@viewers {n} {stacker.watching()}\n")
    with _ws(web) as first, _ws(web) as second:
        time.sleep(0.3)
        _say(second, type="visibility", hidden=True)
        time.sleep(0.3)
        assert parse_viewers(lines[-1]) == 2 and parse_watching(lines[-1]) == 1
        _say(second, type="visibility", hidden=False)
        time.sleep(0.3)
        assert parse_watching(lines[-1]) == 2
    assert parse_watching("@@viewers 3") is None and parse_viewers("@@viewers 3") == 3
    assert parse_viewers("@@viewers x y") is None
