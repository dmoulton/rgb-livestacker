"""The web control page: who may use it, what it may change, and running the
stacker from it."""

import http.client
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import livestacker.control as control
from livestacker.server import LOGIN_MAX_FAILS
from livestacker.session import load_settings
from tests.test_server_clients import _free_port


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A control service whose "home folder" is inside tmp_path."""
    home = tmp_path / "home"
    (home / "nina" / "M45").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    ctl = control.Controller(tmp_path / "settings.json", tmp_path / "control.json")
    httpd = control.make_server(ctl, 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield Site(ctl, httpd.server_address[1], tmp_path)
    ctl.stop()
    httpd.shutdown()
    httpd.server_close()


class Site:
    def __init__(self, ctl, port, tmp):
        self.ctl, self.port, self.tmp = ctl, port, tmp
        self.cookie = None

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = dict(headers or {})
        if self.cookie:
            headers.setdefault("Cookie", self.cookie)
        if body is not None:
            headers.setdefault("Content-Type", "application/json")
            body = json.dumps(body)
        conn.request(method, path, body=body, headers=headers)
        reply = conn.getresponse()
        data = reply.read()
        conn.close()
        cookie = reply.headers.get("Set-Cookie")
        if cookie:
            self.cookie = cookie.split(";")[0]
        if reply.headers.get("Content-Type") == "application/json":
            data = json.loads(data)
        return reply.status, data

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.request("POST", path, body or {}, **kw)

    def sign_in(self):
        assert self.post("/api/setup", {"password": "boss"})[0] == 200

    def state(self, since=0):
        status, data = self.get(f"/api/state?since={since}")
        assert status == 200, data
        return data


def _remote(monkeypatch):
    """From here on requests count as coming from another device."""
    monkeypatch.setattr(control, "_peer_is_loopback", lambda address: False)


def test_the_password_is_set_at_the_computer_and_stored_hashed(site, monkeypatch):
    assert site.get("/api/me")[1] == {"configured": False, "signed_in": False,
                                      "local": True}
    assert site.get("/api/state")[0] == 401
    assert site.post("/api/start")[0] == 401
    with monkeypatch.context() as m:
        _remote(m)
        assert site.post("/api/setup", {"password": "mine"})[0] == 403
    site.sign_in()
    saved = site.tmp / "control.json"
    assert "boss" not in saved.read_text()
    if sys.platform != "win32":
        assert saved.stat().st_mode & 0o077 == 0                  # ours alone
    assert site.post("/api/setup", {"password": "other"})[0] == 400   # already set
    assert site.state()["running"] is False


def test_signing_in_and_out_and_guessing(site):
    site.sign_in()
    site.post("/api/logout")
    assert site.get("/api/state")[0] == 401
    assert site.post("/api/login", {"password": "boss"})[0] == 200
    assert site.state()
    site.cookie = None
    for _ in range(LOGIN_MAX_FAILS):
        assert site.post("/api/login", {"password": "no"})[0] == 403
    assert site.post("/api/login", {"password": "boss"})[0] == 429


def test_only_the_local_network_and_our_own_page(site, monkeypatch):
    site.sign_in()
    # a public tunnel, or a web page that points its own name at this computer
    for host in ("abc123.lhr.life", "evil.example:8090", "8.8.8.8"):
        assert site.get("/", headers={"Host": host})[0] == 403
    for host in ("192.168.8.20:8090", "localhost:8090", "[::1]:8090"):
        assert site.get("/", headers={"Host": host})[0] == 200
    # another site's page can't post here
    assert site.post("/api/stop", headers={"Origin": "http://evil.example"})[0] == 403
    assert site.request("POST", "/api/stop",
                        headers={"Content-Type": "text/plain"})[0] == 403
    with monkeypatch.context() as m:
        m.setattr(control, "_peer_is_local_network", lambda address: False)
        assert site.get("/")[0] == 403
    assert control._peer_is_local_network("192.168.1.9")
    assert control._peer_is_local_network("100.64.3.2")          # e.g. a VPN's
    assert not control._peer_is_local_network("8.8.8.8")


def test_from_another_device_folders_stay_inside_the_approved_places(site, monkeypatch):
    site.sign_in()
    inside, outside = site.tmp / "home" / "nina" / "M45", site.tmp / "elsewhere"
    _remote(monkeypatch)
    assert site.get(f"/api/browse?path={outside}")[0] == 400
    assert site.get(f"/api/browse?path={site.tmp}/home/../elsewhere")[0] == 400
    assert site.post("/api/folders", {"add": str(outside)})[0] == 400
    assert site.post("/api/settings", {"dark": str(outside)})[0] == 400
    top = site.get("/api/browse?path=")[1]
    assert [d["path"] for d in top["dirs"]] == [str((site.tmp / "home").resolve())]
    home = site.get(f"/api/browse?path={site.tmp / 'home'}")[1]
    assert home["parent"] == "" and [d["name"] for d in home["dirs"]] == ["nina"]
    assert site.post("/api/folders", {"add": str(inside)})[0] == 200
    assert [f["path"] for f in site.state()["folders"]] == [str(inside.resolve())]


def test_at_the_computer_any_folder_can_be_chosen_and_is_then_allowed(site, monkeypatch):
    site.sign_in()
    outside = site.tmp / "elsewhere"
    assert site.post("/api/folders", {"add": str(outside)})[0] == 200
    _remote(monkeypatch)
    assert site.get(f"/api/browse?path={outside}")[0] == 200


def test_settings_are_checked_and_shared_with_the_window(site):
    site.sign_in()
    for bad in ({"crop_top": -1}, {"crop_top": ""}, {"mode": "delete"},
                {"web_port": 80}, {"share_lan": "yes"}, {"max_viewers": 0}):
        assert site.post("/api/settings", bad)[0] == 400, bad
    assert site.post("/api/settings", {"crop_bottom": "15", "share_lan": True,
                                       "object_name": "M45\n<b>"})[0] == 200
    values, _ = load_settings(site.tmp / "settings.json")
    assert values["crop_bottom"] == 15 and values["share_lan"] is True
    assert values["object_name"] == "M45<b>" and values["web_port"] == 8080


def test_passwords_for_the_viewing_page_are_never_sent_back(site):
    site.sign_in()
    assert site.post("/api/passwords", {"viewer": "watch-me"})[0] == 200
    assert site.post("/api/passwords", {"host": "watch-me"})[0] == 400
    assert site.post("/api/passwords", {"host": "lead-me"})[0] == 200
    state = site.state()
    assert state["viewer_password"] is True and state["host_password"] is True
    assert "watch-me" not in json.dumps(state) and "lead-me" not in json.dumps(state)
    assert "watch-me" not in (site.tmp / "control.json").read_text()


def _subs(folder):
    yy, xx = np.mgrid[0:200, 0:240]
    rng = np.random.default_rng(1)
    stars = rng.integers(20, 180, (40, 2))
    for i, name in enumerate("RGB"):
        img = 1000.0 + rng.normal(0, 3, yy.shape)
        for cy, cx in stars:
            img += 4000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 3.0))
        h = fits.Header()
        h.update({"IMAGETYP": "LIGHT", "FILTER": name, "EXPTIME": 5, "OBJECT": "M45"})
        fits.PrimaryHDU(img.astype(np.float32), h).writeto(folder / f"{i}.fits")


def test_start_stop_and_what_the_stacker_reports(site):
    site.sign_in()
    folder = site.tmp / "home" / "nina" / "M45"
    _subs(folder)
    assert site.post("/api/start")[0] == 400                       # no folder yet
    site.post("/api/folders", {"add": str(folder)})
    assert site.state()["settings"]["object_name"] == "M45"         # filled in
    web, ws = _free_port(), _free_port()
    site.ctl.values.update(web_port=web, ws_port=ws)
    site.ctl._save()

    assert site.post("/api/start")[1] == {"ok": True}
    assert site.post("/api/start")[0] == 400                        # already running
    for _ in range(300):
        state = site.state()
        if any("stacked 2.fits" in line for line in state["log"]):
            break
        time.sleep(0.1)
    else:
        raise AssertionError("\n".join(state["log"]))
    assert state["running"] and state["web_port"] == web and not state["restart_needed"]
    assert not any(line.startswith("@@") for line in state["log"])

    site.post("/api/settings", {"max_viewers": 3})                  # applies live
    site.post("/api/settings", {"away_minutes": 12})                # so does this
    assert not site.state()["restart_needed"]
    for _ in range(100):
        if any("away times are now 12 and 5" in line for line in site.state()["log"]):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the running stacker was not told")
    assert site.post("/api/settings", {"away_answer_minutes": 0})[0] == 400
    site.post("/api/settings", {"crop_top": 4})
    assert site.state()["restart_needed"]

    assert site.post("/api/stop")[0] == 200
    for _ in range(100):
        if not site.state()["running"]:
            break
        time.sleep(0.05)
    state = site.state()
    assert state["running"] is False and state["exit_code"] is None  # not an "error"


def test_a_stacker_that_fails_by_itself_says_so(site):
    site.sign_in()
    folder = site.tmp / "home" / "nina" / "M45"
    _subs(folder)
    site.post("/api/folders", {"add": str(folder)})
    web = _free_port()
    site.ctl.values.update(web_port=web, ws_port=web)              # can't both bind
    site.ctl._save()
    site.post("/api/start")
    for _ in range(200):
        state = site.state()
        if not state["running"]:
            break
        time.sleep(0.05)
    assert state["exit_code"] and any("error:" in line for line in state["log"])


def test_starting_asks_first_when_something_looks_wrong(site, monkeypatch):
    site.sign_in()
    folder = site.tmp / "home" / "nina" / "M45"
    site.post("/api/folders", {"add": str(folder)})
    _remote(monkeypatch)
    reply = site.post("/api/start")[1]                              # sharing is off
    assert "Sharing is off" in reply["confirm"] and site.ctl.proc is None
