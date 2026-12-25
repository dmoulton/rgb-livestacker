"""The host's message: sent from the host's page, shown to every viewer."""

import json
import time

from livestacker.server import HOST_COOKIE, MESSAGE_MAX
from tests.test_control import _subs, site                 # noqa: F401 (a fixture)
from tests.test_host_view import _Browser, _host_cookie, _post, _server, _wait
from tests.test_server_clients import _free_port


def _say(browser, text):
    browser.ws.send(json.dumps({"type": "message", "text": text}))


def _message(browser, timeout=5):
    """The next status that changes the message this browser has."""
    end = time.time() + timeout
    while time.time() < end:
        got = browser.next("status", end - time.time())["message"]
        if got != browser.status["message"]:
            browser.status["message"] = got
            return got
    raise AssertionError("the message didn't change")


def test_the_hosts_message_reaches_everyone_including_late_joiners():
    stacker, web = _server()
    viewer = _Browser(web)
    assert viewer.status["message"] is None
    host = _Browser(web, _host_cookie(web))
    _say(host, "Moving to M42,\n back in   5 minutes")
    got = _message(viewer)
    assert got["text"] == "Moving to M42, back in 5 minutes"
    assert _Browser(web).status["message"] == got
    time.sleep(0.01)
    _say(host, got["text"])                     # again: new, so it reappears
    again = _message(viewer)
    assert again["text"] == got["text"] and again["id"] > got["id"]
    _say(host, "")
    assert _message(viewer) is None and stacker.message is None


def test_only_a_signed_in_host_can_send_one():
    stacker, web = _server()
    _say(_Browser(web), "not me")
    _say(_Browser(web, f"{HOST_COOKIE}=made-up"), "nor me")
    cookie = _host_cookie(web)
    host = _Browser(web, cookie)
    assert _post(web, "/host/logout", cookie=cookie)[0] in (200, 204, 303)
    _say(host, "signed out")
    time.sleep(0.5)
    assert stacker.message is None


def test_long_or_odd_text_is_tidied():
    stacker, _ = _server()
    stacker.set_message("x" * 500)
    assert len(stacker.message["text"]) == MESSAGE_MAX
    stacker.set_message("a\x00b\u202e c <b>")
    assert stacker.message["text"] == "ab c <b>"       # (shown as text, never markup)
    stacker.set_message("   ")
    assert stacker.message is None
    for junk in ("", "null", "[]", '{"id": "x"}', "not json"):
        stacker.restore_message(junk)
        assert stacker.message is None


def test_the_message_is_still_there_after_a_restart(site):     # noqa: F811
    site.sign_in()
    folder = site.tmp / "home" / "nina" / "M45"
    _subs(folder)
    site.post("/api/folders", {"add": str(folder)})
    web, ws = _free_port(), _free_port()
    site.ctl.values.update(web_port=web, ws_port=ws)
    site.ctl._save()
    site.ctl.host_password = "boss"

    def start():
        assert site.post("/api/start")[1] == {"ok": True}
        for _ in range(200):
            try:
                return _Browser(web)
            except Exception:           # the page is up before the live connection
                time.sleep(0.05)
        raise AssertionError("\n".join(site.state()["log"]))

    start()
    host = _Browser(web, _host_cookie(web))
    _say(host, "Back soon ✨")
    _wait(lambda: "soon" in site.ctl.message)
    saved = json.loads(site.ctl.message)
    assert saved["text"] == "Back soon ✨"
    assert not any(line.startswith("@@") for line in site.state()["log"])
    site.post("/api/stop")
    _wait(lambda: not site.state()["running"])
    assert start().status["message"] == saved
