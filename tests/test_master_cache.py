"""Combined calibration masters are saved and reused, and the server says what it
is doing while it builds one."""

import asyncio
import json
import os
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from websockets.sync.client import connect

import livestacker.calibration as cal_mod
from livestacker.calibration import (CACHE_DIR, Calibrator, build_flats,
                                     check_calibration, load_bias, load_dark)
from livestacker.config import StackConfig
from livestacker.server import LiveStacker
from tests.test_server_clients import _free_port, _star_frame

H, W = 40, 60


def _write(path, level, seed=0, filt="R", exp=2.0, bayer=None, typ="FLAT"):
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = fits.Header()
    for k, v in (("FILTER", filt), ("EXPTIME", exp), ("GAIN", 30), ("OFFSET", 30),
                 ("IMAGETYP", typ)):
        hdr[k] = v
    if bayer:
        hdr["BAYERPAT"] = bayer
    data = level + np.random.default_rng(seed).normal(0, 3, (H, W))
    fits.PrimaryHDU(data.astype(np.float32), hdr).writeto(path, overwrite=True)
    return path


def _flats(folder, n=5, **kw):
    for i in range(n):
        _write(folder / f"f{i}.fits", 3000.0, seed=i, **kw)
    return folder


def _counting(monkeypatch):
    calls = []
    real = cal_mod.median_combine
    monkeypatch.setattr(cal_mod, "median_combine",
                        lambda files, **kw: (calls.append(len(files)), real(files, **kw))[1])
    return calls


def test_a_combined_flat_is_saved_and_reused(tmp_path, monkeypatch):
    folder = _flats(tmp_path / "FLAT")
    calls = _counting(monkeypatch)
    first = build_flats(folder)["R"]
    saved = folder / CACHE_DIR / "flat_R.fit"
    assert saved.exists() and calls == [5]
    header = fits.getheader(saved)
    assert header["IMAGETYP"] == "MASTER FLAT" and header["WSCOUNT"] == 5
    again = build_flats(folder)["R"]
    assert calls == [5]                                    # not combined again
    assert np.array_equal(first.data, again.data)
    assert "(R, 5 frames)" in again.source                  # the saved file isn't counted


def test_it_is_rebuilt_when_the_frames_change(tmp_path, monkeypatch):
    folder = _flats(tmp_path / "FLAT")
    calls = _counting(monkeypatch)
    build_flats(folder)
    _write(folder / "f5.fits", 3000.0, seed=9)             # one added
    build_flats(folder)
    assert calls == [5, 6]
    (folder / "f5.fits").unlink()                           # one removed
    build_flats(folder)
    assert calls == [5, 6, 5]
    st = (folder / "f0.fits").stat()
    os.utime(folder / "f0.fits", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))   # one replaced
    build_flats(folder)
    assert calls == [5, 6, 5, 5]
    (folder / CACHE_DIR / "flat_R.fit").write_bytes(b"damaged")
    assert build_flats(folder)["R"].data.shape == (H, W)   # rebuilt, no error
    assert calls[-1] == 5 and len(calls) == 5


def test_each_filter_and_darks_and_bias_get_their_own_saved_master(tmp_path, monkeypatch):
    flats = _flats(tmp_path / "flats", n=3)
    for i in range(3):
        _write(flats / f"g{i}.fits", 3000.0, seed=i, filt="G")
    for i in range(3):
        _write(tmp_path / "dark" / f"d{i}.fits", 520.0, seed=i, exp=30, typ="DARK")
        _write(tmp_path / "bias" / f"b{i}.fits", 500.0, seed=i, exp=0.01, typ="BIAS")
    calls = _counting(monkeypatch)
    for _ in range(2):
        build_flats(flats)
        load_dark(tmp_path / "dark", load_bias(tmp_path / "bias"))
    assert len(calls) == 4                                  # R, G, bias, dark: once each
    assert sorted(p.name for p in (flats / CACHE_DIR).iterdir()) == ["flat_G.fit", "flat_R.fit"]
    assert (tmp_path / "dark" / CACHE_DIR / "dark_30s_gain30_offset30.fit").exists()
    assert (tmp_path / "bias" / CACHE_DIR / "bias_gain30_offset30.fit").exists()


def test_the_saved_master_can_be_chosen_directly(tmp_path):
    folder = _flats(tmp_path / "FLAT", filt="OSC", bayer="RGGB")
    built = build_flats(folder)["OSC"]
    direct = build_flats(folder / CACHE_DIR / "flat_OSC.fit")["OSC"]
    assert direct.bayer == "RGGB" and np.allclose(direct.data, built.data)


def test_a_folder_that_cannot_be_written_still_works(tmp_path, monkeypatch):
    folder = _flats(tmp_path / "FLAT")

    def refuse(*a, **kw):
        raise PermissionError("read-only")
    monkeypatch.setattr(os, "replace", refuse)
    assert build_flats(folder)["R"].data.shape == (H, W)


def test_activity_is_reported_while_building_only(tmp_path, monkeypatch):
    folder = _flats(tmp_path / "FLAT")
    said = []
    monkeypatch.setattr(cal_mod, "on_activity", said.append)
    build_flats(folder)
    assert said[0] == "Building master flat from 5 frames" and said[-1] == ""
    assert any("combining 100%" in s for s in said)
    said.clear()
    build_flats(folder)                                     # saved: nothing to report
    assert said == []


def test_check_calibration_catches_wrong_choices_without_building(tmp_path, monkeypatch):
    calls = _counting(monkeypatch)
    check_calibration(_flats(tmp_path / "FLAT"))
    with pytest.raises(FileNotFoundError):
        check_calibration(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        check_calibration(tmp_path / "empty")
    assert calls == []


def _wait(condition, seconds=10):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_the_page_is_reachable_while_calibration_builds_and_subs_wait(tmp_path):
    cfg = StackConfig(hot_pixel_enabled=False, background_enabled=False,
                      auto_white_balance=False, sigma_clip_enabled=False,
                      min_preview_interval=0.0)
    ws_port, web_port = _free_port(), _free_port()
    release = threading.Event()
    stacker = None

    def setup():
        cal_mod.on_activity("Building master flat from 20 frames: reading 3 of 20")
        release.wait(10)
        return Calibrator(cfg)
    stacker = LiveStacker(cfg, "127.0.0.1", ws_port, web_port, None, setup=setup)
    import livestacker.server as server_mod
    original = server_mod.load_frame
    server_mod.load_frame = lambda path: _star_frame(0)
    try:
        threading.Thread(target=lambda: asyncio.run(stacker.run()), daemon=True).start()
        assert _wait(lambda: stacker.activity != "")
        stacker.submit_file(Path("a.fits"))
        with connect(f"ws://127.0.0.1:{ws_port}", max_size=None) as c:
            status = json.loads(c.recv(timeout=5))
            assert status["activity"].startswith("Building master flat")
            time.sleep(0.5)
            assert stacker.pipeline.accepted == 0           # the sub is waiting
            release.set()
            assert _wait(lambda: stacker.pipeline.accepted == 1)
            assert _wait(lambda: stacker.activity == "")
    finally:
        release.set()
        server_mod.load_frame = original
        stacker._threadsafe(stacker._finished.set)


def test_a_failed_build_stops_with_the_usual_error(tmp_path, capsys):
    from livestacker.__main__ import main
    folder = _flats(tmp_path / "FLAT", n=2)
    hdr = fits.getheader(folder / "f0.fits")
    fits.PrimaryHDU(np.ones((H + 2, W), np.float32), hdr).writeto(folder / "odd.fits")
    (tmp_path / "subs").mkdir()
    code = main(["--replay", str(tmp_path / "subs"), "--flat", str(folder),
                 "--web-port", str(_free_port()), "--ws-port", str(_free_port())])
    assert code == 2
    err = capsys.readouterr().err
    assert "error: --flat" in err and "differ in size" in err


def test_launcher_reads_the_activity_lines():
    pytest.importorskip("tkinter")
    from livestacker.launcher import parse_activity
    assert parse_activity("@@activity Building master flat from 20 frames\n") == \
        "Building master flat from 20 frames"
    assert parse_activity("@@activity \n") == "" and parse_activity("@@activity\n") == ""
    assert parse_activity("@@viewers 2\n") is None
    assert parse_activity("21:00 INFO something\n") is None
