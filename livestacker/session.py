"""Running a stacking session: the options, the command line they become and
what the running stacker reports back.

Shared by the launcher window (launcher.py) and the web control page
(control.py), so an option added here reaches both. No Tk in here."""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

SETTINGS = Path(__file__).resolve().parent.parent / "launcher-settings.json"

DEFAULTS = {
    "mode": "watch",
    "object_name": "",
    "object_auto": False,      # the name was filled in from the folder, not typed
    "interval": 2.0,
    "catch_up": True,
    "bias": "",
    "dark": "",
    "flat": "",
    "crop_top": 0,
    "crop_bottom": 0,
    "crop_left": 0,
    "crop_right": 0,
    "hot_pixel": True,
    "sigma_clip": True,
    "sigma_clip_kappa": 3.0,
    "background": True,
    "auto_wb": True,
    "narrowband": True,
    "preview_px": 1600,
    "share_lan": False,
    "web_port": 8080,
    "ws_port": 8081,
    "open_browser": True,
    "max_viewers": 16,
    "away_minutes": 5,         # page hidden this long: ask "Are you watching?"
    "away_answer_minutes": 5,  # ... and disconnect if not answered in this
    "osc_debayer": "auto",
    "source_open": True,       # whether the Source section is expanded
    "calibration_open": True,  # ... and the Calibration section
}


VIEWERS_MARKER = "@@viewers "     # keep in step with __main__.VIEWERS_MARKER
LIMIT_MARKER = "@@max_viewers "   # ... and __main__.LIMIT_MARKER
IDLE_MARKER = "@@away "           # ... and __main__.IDLE_MARKER
ACTIVITY_MARKER = "@@activity "   # ... and __main__.ACTIVITY_MARKER


def lan_address() -> str | None:
    """This computer's address on the local network, or None if it has none."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            # nothing is sent: this only asks which of our addresses would be used
            s.connect(("10.255.255.255", 1))
            found = [s.getsockname()[0]]
    except OSError:
        found = []
    if not found or found[0].startswith(("127.", "0.")):
        try:                          # a network with no route out (a field hotspot)
            found = socket.gethostbyname_ex(socket.gethostname())[2]
        except OSError:
            found = []
    return next((a for a in found if not a.startswith(("127.", "0.", "169.254."))), None)


def parse_activity(line: str) -> str | None:
    """What the server says it is building ('' = finished), or None if the line
    isn't about that."""
    if not line.startswith(ACTIVITY_MARKER.rstrip()):
        return None
    return line[len(ACTIVITY_MARKER):].strip()


def _viewer_numbers(line: str) -> list[int]:
    """The numbers from a '@@viewers N W' line the server prints, else none."""
    if not line.startswith(VIEWERS_MARKER):
        return []
    try:
        return [max(0, int(x)) for x in line[len(VIEWERS_MARKER):].split()]
    except ValueError:
        return []


def parse_viewers(line: str) -> int | None:
    """How many browsers are connected, if this line says."""
    numbers = _viewer_numbers(line)
    return numbers[0] if numbers else None


def parse_watching(line: str) -> int | None:
    """How many of them have the page on screen, if this line says."""
    numbers = _viewer_numbers(line)
    return numbers[1] if len(numbers) > 1 else None


def _covers(outer: str, inner: str) -> bool:
    """Is `inner` the same folder as `outer`, or inside it? (A watch already searches
    subfolders, so listing both would only stack everything twice.)"""
    try:
        a, b = Path(outer).resolve(), Path(inner).resolve()
    except OSError:
        return False
    return a == b or a in b.parents


def add_folder(folders: list[str], new: str) -> tuple[list[str], str]:
    """The folder list with `new` added, and a note for the user when that changed
    more than the obvious: skipped because a listed folder already covers it, or
    replacing listed folders that lie inside it."""
    for f in folders:
        if _covers(f, new):
            return list(folders), f"Already covered by {f}."
    inside = [f for f in folders if _covers(new, f)]
    kept = [f for f in folders if f not in inside]
    note = (f"Replaced {len(inside)} folder{'s' if len(inside) != 1 else ''} "
            "that lie inside it." if inside else "")
    return kept + [new], note


def split_existing(folders: list[str]) -> tuple[list[str], list[str]]:
    """(folders that exist, folders that don't)."""
    ok = [f for f in folders if Path(f).is_dir()]
    return ok, [f for f in folders if f not in ok]


def load_settings(path: Path) -> tuple[dict, list[str]]:
    """(options, folders) from the settings file, with defaults for what it lacks."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    values = {k: data.get(k, v) for k, v in DEFAULTS.items()}
    folders = data.get("folders")
    if not isinstance(folders, list):            # settings from before there were several
        folders = [data["folder"]] if data.get("folder") else []
    return values, [f for f in folders if isinstance(f, str) and f.strip()]


def save_settings(path: Path, values: dict, folders: list[str]) -> None:
    data = dict(values, folders=list(folders),
                folder=folders[0] if folders else "")     # (for an older launcher)
    try:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def limit_of(value) -> int | None:
    """A 'max browsers' value as a number, or None if it holds nonsense."""
    try:
        n = int(float(value))
    except (ValueError, TypeError):
        return None
    return n if 1 <= n <= 500 else None


AWAY_LIMITS = {"away_minutes": (1, 240), "away_answer_minutes": (1, 60)}


def _away(v: dict, key: str) -> int:
    lo, hi = AWAY_LIMITS[key]
    try:
        n = int(float(v[key]))
    except (ValueError, TypeError):
        n = 0
    if not lo <= n <= hi:
        raise ValueError(f"{key.replace('_', ' ')} must be from {lo} to {hi}.")
    return n


def build_command(v: dict, folders: list[str]) -> list[str]:
    """The `python -m livestacker ...` command for these options. `folders` are
    the ones to use (already checked to exist). Raises ValueError."""
    limit = limit_of(v["max_viewers"])
    if limit is None:
        raise ValueError("Max browsers must be a number from 1 to 500.")
    cmd = [sys.executable, "-m", "livestacker", "--exit-with-launcher", "-v"]
    for folder in folders:
        cmd += [f"--{v['mode']}", folder]
    if v["mode"] == "replay":
        cmd += ["--interval", str(v["interval"])]
    elif not v["catch_up"]:
        cmd.append("--no-catch-up")
    osc = {"full": "bilinear", "half": "superpixel"}.get(v["osc_debayer"], "auto")
    cmd += ["--osc-debayer", osc, "--max-viewers", str(limit)]
    cmd += ["--away-minutes", str(_away(v, "away_minutes")),
            "--away-answer-minutes", str(_away(v, "away_answer_minutes"))]
    name = str(v["object_name"]).strip()
    if name:
        cmd.append(f"--object-name={name}")        # (= so it may start with "-")
    for key in ("bias", "dark", "flat"):
        val = str(v[key]).strip()
        if val:
            cmd += [f"--{key}", val]
    if not v["hot_pixel"]:
        cmd.append("--no-hot-pixel")
    if not v["sigma_clip"]:
        cmd.append("--no-sigma-clip")
    else:
        cmd += ["--sigma-clip-kappa", str(v["sigma_clip_kappa"])]
    if not v["background"]:
        cmd.append("--no-background")
    if not v["auto_wb"]:
        cmd.append("--no-auto-wb")
    if not v["narrowband"]:
        cmd.append("--no-narrowband")
    cmd += ["--preview-px", str(v["preview_px"])]
    for edge in ("top", "bottom", "left", "right"):
        val = str(v[f"crop_{edge}"]).strip()
        if val and val not in ("0", "0.0"):
            cmd += [f"--crop-{edge}", val]
    cmd += ["--host", "0.0.0.0" if v["share_lan"] else "127.0.0.1"]
    cmd += ["--web-port", str(v["web_port"]), "--ws-port", str(v["ws_port"])]
    return cmd


def child_environment(environ, password: str, host_password: str) -> dict:
    """The stacker's environment: passwords go this way so they never appear in a
    command line."""
    env = dict(environ)
    for key, value in (("LIVESTACK_PASSWORD", password),
                       ("LIVESTACK_HOST_PASSWORD", host_password)):
        env.pop(key, None)
        if value:
            env[key] = value
    return env


def target_names(folders: list[str]) -> dict[str, str]:
    """folder -> the object its frames name, for those that name one."""
    from .fitsframe import guess_object           # (pulls in astropy: only when needed)
    names = {}
    for f in folders:
        try:
            name = guess_object(f)
        except Exception:
            name = ""
        if name:
            names[f] = name
    return names
