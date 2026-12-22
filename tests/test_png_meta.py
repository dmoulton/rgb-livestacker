"""What the saved PNG records about itself."""

import io
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

from livestacker.config import StackConfig, StretchParams
from livestacker.fitsframe import load_frame
from livestacker.pipeline import Pipeline
from livestacker.pngmeta import Sub, describe, duration
from livestacker.rawframe import _time_from_name

CFG = dict(background_enabled=False, auto_white_balance=False,
           min_subs_for_background=1, display_border_erode=0)
SITE_LAT, SITE_LONG = 41.234567, -87.654321


def _stars(nebula=0.0):
    yy, xx = np.mgrid[0:200, 0:240]
    rng = np.random.default_rng(3)
    img = 1000.0 + rng.normal(0, 3, yy.shape)
    for cy, cx in rng.integers(20, 180, (40, 2)):
        img += 4000 * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / 3.0))
    img += nebula * np.exp(-(((yy - 100) ** 2 + (xx - 120) ** 2) / 450.0))
    return img.astype(np.float32)


def _sub(folder, name, filt, exptime, minute, **extra):
    h = fits.Header()
    h.update({"IMAGETYP": "LIGHT", "FILTER": filt, "EXPTIME": exptime,
              "OBJECT": "IC 434", "INSTRUME": "TestCam", "TELESCOP": "TestScope",
              "FOCALLEN": 728.0, "GAIN": 30,
              "DATE-OBS": f"2026-11-07T04:{minute:02d}:00.1234567",
              "DATE-LOC": f"2026-11-06T22:{minute:02d}:00.1234567",
              "SITELAT": SITE_LAT, "SITELONG": SITE_LONG, "SITEELEV": 222.5, **extra})
    nebula = 3000.0 if filt == "Ha" else 0.0      # else there is no Ha to add
    fits.PrimaryHDU(_stars(nebula), h).writeto(folder / name)
    return load_frame(folder / name)


def _session(tmp_path, **cfg):
    p = Pipeline(StackConfig(**CFG, **cfg))
    for i, (filt, exptime) in enumerate([("R", 30), ("G", 30), ("B", 30), ("Ha", 300)]):
        assert p.ingest(_sub(tmp_path, f"{filt}.fits", filt, exptime, 10 + i)).ok
    return p


def _open(png):
    img = Image.open(io.BytesIO(png))
    img.load()
    return img


def test_the_png_describes_the_stack(tmp_path):
    png = _session(tmp_path).snapshot_png(StretchParams())
    img = _open(png)
    text = img.text
    assert text["Title"] == "IC 434"
    assert text["Software"].startswith("WebStacker ")
    assert text["Source"] == "TestCam, TestScope"
    assert text["Creation Time"] == "2026-11-06T22:10:00"      # local, first sub
    d = text["Description"]
    assert d.startswith("IC 434 · R 1 × 30 s, G 1 × 30 s, B 1 × 30 s")
    assert "TestCam" in d and "TestScope, 728 mm" in d and d.endswith("gain 30")
    assert "<dc:title>" in text["XML:com.adobe.xmp"]

    exif = img.getexif()
    assert exif[272] == "TestCam" and "IC 434" in exif[270]
    sub = exif.get_ifd(0x8769)
    assert sub[36867] == "2026:11:06 22:10:00"
    assert float(sub[37386]) == 728.0 and sub[42036] == "TestScope"
    assert 34855 not in sub                      # a FITS gain is not an ISO
    assert b"sRGB" in png[:200]


def test_the_observing_site_is_never_written(tmp_path):
    png = _session(tmp_path).snapshot_png(StretchParams())
    img = _open(png)
    everything = " ".join(img.text.values()) + str(dict(img.getexif()))
    for secret in ("41.23", "87.65", "222.5", "SITE"):
        assert secret not in everything
    assert not img.getexif().get_ifd(0x8825)     # no GPS block


def test_only_the_filters_in_the_picture_are_counted(tmp_path):
    p = _session(tmp_path)
    plain = _open(p.snapshot_png(StretchParams(narrowband=False))).text["Description"]
    assert "Ha" not in plain and "1 min 30 s total" in plain
    with_ha = _open(p.snapshot_png(StretchParams(ha=1.0))).text["Description"]
    assert "Ha 1 × 5 min" in with_ha and "6 min 30 s total" in with_ha
    exif = _open(p.snapshot_png(StretchParams(ha=1.0))).getexif()
    assert float(exif.get_ifd(0x8769)[33434]) == 390.0


def test_typed_name_wins_and_odd_characters_survive(tmp_path):
    p = _session(tmp_path, object_name="Flame & <Horse> ★")
    text = _open(p.snapshot_png(StretchParams())).text
    assert text["Title"] == "Flame & <Horse> ★"
    assert "Flame &amp; &lt;Horse&gt; ★" in text["XML:com.adobe.xmp"]


def test_wording():
    assert duration(45) == "45 s" and duration(630) == "10 min 30 s"
    assert duration(7500) == "2 h 5 min" and duration(3599.8) == "1 h"
    osc = [Sub("RGB", 15, iso=1600, camera="Canon EOS Rebel T6i")] * 42
    assert describe("M45", osc) == (
        "M45 · 42 × 15 s · 10 min 30 s total · Canon EOS Rebel T6i · ISO 1600")
    mixed = [Sub("RGB", 15), Sub("RGB", 30)]
    assert describe("", mixed) == "2 subs, 45 s · 45 s total"


def test_the_time_in_a_nina_file_name():
    name = Path("2026-12-06_19-43-09_15.00s_0000.cr2")
    assert _time_from_name(name) == "2026-12-06T19:43:09"
    assert _time_from_name(Path("IMG_1234.CR2")) == ""
