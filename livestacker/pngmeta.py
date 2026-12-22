"""What a saved PNG says about itself: title, exposure, equipment, capture time.

Only the fields listed here are ever written. The frames' headers also hold the
observing site's coordinates, which must never end up in a file that anyone
watching the stack can download.

Written three ways, because programs differ in what they read: PNG text chunks,
XMP (title and caption in photo apps) and EXIF (date and camera)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from xml.sax.saxutils import escape

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from . import __version__

SOFTWARE = f"WebStacker {__version__}"
_ORDER = ("R", "G", "B", "L", "H", "O", "S")
_NAMES = {"H": "Ha", "O": "OIII", "S": "SII"}


@dataclass(frozen=True)
class Sub:
    """One stacked light, as far as the description needs it."""
    filter: str                      # "R".."S", or "RGB" for a colour camera's
    exptime: float                   # seconds
    date_obs: str = ""               # UTC (camera raw: the camera's clock)
    date_local: str = ""             # local time, if the file records it
    make: str = ""
    camera: str = ""
    telescope: str = ""
    focal_length: float | None = None    # mm
    gain: float | None = None
    iso: float | None = None


def duration(seconds: float) -> str:
    """'45 s', '10 min 30 s', '2 h 5 min'."""
    if seconds < 60:
        return f"{seconds:g} s"
    minutes, secs = divmod(round(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {secs} s" if secs else f"{minutes} min"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _unique(values) -> list:
    return list(dict.fromkeys(v for v in values if v))


def _count(subs: list[Sub]) -> str:
    times = {s.exptime for s in subs}
    if len(times) == 1:
        return f"{len(subs)} × {duration(times.pop())}"
    return f"{len(subs)} subs, {duration(sum(s.exptime for s in subs))}"


def describe(object_name: str, subs: list[Sub]) -> str:
    """'M45 · 42 × 15 s · 10 min 30 s total · Canon EOS Rebel T6i · ISO 1600'."""
    groups: dict[str, list[Sub]] = {}
    for s in subs:
        groups.setdefault(s.filter, []).append(s)
    names = sorted(groups, key=lambda f: (_ORDER.index(f) if f in _ORDER else len(_ORDER), f))
    parts = [object_name]
    if names == ["RGB"]:
        parts.append(_count(groups["RGB"]))
    else:
        parts.append(", ".join(f"{_NAMES.get(f, f)} {_count(groups[f])}" for f in names))
    if len(subs) > 1:
        parts.append(f"{duration(sum(s.exptime for s in subs))} total")
    parts.append(" / ".join(_unique(s.camera for s in subs)))
    optics = _unique(s.telescope for s in subs)
    focal = _unique(s.focal_length for s in subs)
    parts.append(", ".join([" / ".join(optics)] * bool(optics)
                           + [f"{f:g} mm" for f in focal]))
    isos = _unique(s.iso for s in subs)
    gains = [s.gain for s in subs if s.gain is not None and s.iso is None]
    if isos:
        parts.append("ISO " + "/".join(f"{v:g}" for v in isos))
    if gains:
        parts.append("gain " + "/".join(f"{v:g}" for v in dict.fromkeys(gains)))
    return " · ".join(p for p in parts if p)


def captured(subs: list[Sub]) -> tuple[datetime, bool] | None:
    """When the first sub was taken: (time, is it UTC rather than local)."""
    def parse(text):
        try:
            return datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            return None

    local = [t for t in (parse(s.date_local) for s in subs) if t]
    if local:
        return min(local), False
    utc = [t for t in (parse(s.date_obs) for s in subs) if t]
    return (min(utc), True) if utc else None


def _xmp(title: str, description: str, when: str) -> str:
    def alt(tag, text):
        return (f'<dc:{tag}><rdf:Alt><rdf:li xml:lang="x-default">{escape(text)}'
                f"</rdf:li></rdf:Alt></dc:{tag}>")

    date = (f"<xmp:CreateDate>{when}</xmp:CreateDate>"
            f"<photoshop:DateCreated>{when}</photoshop:DateCreated>") if when else ""
    return ('<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
            'xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/">'
            + alt("title", title) + alt("description", description)
            + f"<xmp:CreatorTool>{escape(SOFTWARE)}</xmp:CreatorTool>" + date
            + "</rdf:Description></rdf:RDF></x:xmpmeta>")


def png_info(object_name: str, subs: list[Sub]) -> tuple[PngInfo, Image.Exif]:
    """The `pnginfo` and `exif` to save a stacked picture with."""
    # header text: drop control characters, which XML cannot hold
    object_name = "".join(c for c in object_name if c.isprintable()).strip()
    title = object_name or "WebStacker stack"
    description = describe(object_name, subs)
    camera = next((s.camera for s in subs if s.camera), "")
    make = next((s.make for s in subs if s.make), "")
    telescope = next((s.telescope for s in subs if s.telescope), "")
    focal = next((s.focal_length for s in subs if s.focal_length), None)
    iso = next((s.iso for s in subs if s.iso), None)
    when = captured(subs)
    stamp = ""
    if when:
        stamp = when[0].isoformat() + ("+00:00" if when[1] else "")

    info = PngInfo()
    info.add(b"sRGB", b"\x00")        # the colour space: perceptual rendering
    info.add_itxt("Title", title)
    info.add_itxt("Description", description)
    info.add_itxt("Software", SOFTWARE)
    source = ", ".join(v for v in (camera, telescope) if v)
    if source:
        info.add_itxt("Source", source)
    if stamp:
        info.add_itxt("Creation Time", stamp)
    info.add_itxt("XML:com.adobe.xmp", _xmp(title, description, stamp))

    def plain(text):                  # EXIF text is ASCII
        return (text.replace("×", "x").replace("·", "-")
                .encode("ascii", "replace").decode())

    exif = Image.Exif()
    exif[270] = plain(description)            # ImageDescription
    exif[305] = SOFTWARE
    if make:
        exif[271] = plain(make)
    if camera:
        exif[272] = plain(camera)             # Model
    sub_ifd = exif.get_ifd(0x8769)
    sub_ifd[40961] = 1                        # ColorSpace: sRGB
    total = sum(s.exptime for s in subs)
    if total > 0:
        sub_ifd[33434] = float(total)         # ExposureTime: all the subs together
    if focal:
        sub_ifd[37386] = float(focal)
    if iso:
        sub_ifd[34855] = int(iso)
    if telescope:
        sub_ifd[42036] = plain(telescope)     # LensModel
    if when:
        text = when[0].strftime("%Y:%m:%d %H:%M:%S")
        exif[306] = text
        sub_ifd[36867] = sub_ifd[36868] = text    # taken / digitised
        if when[1]:
            sub_ifd[36881] = "+00:00"             # OffsetTimeOriginal
    return info, exif
