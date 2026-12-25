"""Command-line entry point.

    python -m livestacker                      (the web control page)
    python -m livestacker --watch  "/path/to/capture/folder"
    python -m livestacker --watch  "/drive1/night1" --watch "/drive2/night2"
    python -m livestacker --replay "/path/to/old/session" --interval 1.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import textwrap
import threading

from .calibration import (Calibrator, build_flats, check_calibration, load_bias,
                          load_dark)
from .config import StackConfig
from .fitsframe import DebayeredError
from .server import LiveStacker
from .source import ReplaySource, WatchSource


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="livestacker", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--watch", metavar="DIR", action="append",
                     help="watch a live capture folder for new subs (repeat the "
                          "option to watch several; existing subs are stacked in "
                          "capture-time order)")
    src.add_argument("--replay", metavar="DIR", action="append",
                     help="replay an existing folder as if it were being captured "
                          "(repeatable)")

    p.add_argument("--interval", type=float, default=2.0,
                   help="replay: seconds between frames (default: 2)")
    p.add_argument("--limit", type=int, default=None,
                   help="replay: stop after N frames")
    p.add_argument("--no-catch-up", action="store_true",
                   help="watch: don't ingest FITS already in the folder at "
                        "startup (default: do, so a late start / restart keeps "
                        "the subs on disk)")

    p.add_argument("--host", default="127.0.0.1",
                   help="bind address (default: 127.0.0.1; use 0.0.0.0 for LAN)")
    p.add_argument("--web-port", type=int, default=8080)
    p.add_argument("--ws-port", type=int, default=8081)

    p.add_argument("--bias", metavar="PATH",
                   help="master bias: a FITS file, or a folder of bias subs to "
                        "median-combine (also subtracted from the dark and flats)")
    p.add_argument("--dark", metavar="PATH",
                   help="master dark: a FITS file, or a folder of dark subs to "
                        "median-combine")
    p.add_argument("--flat", metavar="PATH",
                   help="master flat(s): a FITS file, or a folder of raw flats "
                        "(grouped by FILTER, one master per filter)")
    p.add_argument("--no-hot-pixel", action="store_true",
                   help="disable per-frame hot/cold pixel correction")
    p.add_argument("--hot-pixel-sigma", type=float, default=8.0,
                   help="hot-pixel detection threshold in robust sigma (default: 8)")
    p.add_argument("--no-sigma-clip", action="store_true",
                   help="disable rolling per-pixel sigma-clip trail/cosmic rejection")
    p.add_argument("--sigma-clip-kappa", type=float, default=3.0,
                   help="sigma-clip rejection threshold (default: 3.0)")

    p.add_argument("--object-name", default="", metavar="NAME",
                   help="the target's name, shown on the web page")
    p.add_argument("--osc-debayer", choices=("auto", "bilinear", "superpixel"),
                   default="auto",
                   help="colour-sensor (OSC) frames: bilinear = full resolution, "
                        "superpixel = half resolution (faster, ~1/4 the memory), "
                        "auto = full up to 12 MP, half above (default)")
    p.add_argument("--max-viewers", type=int, default=16, metavar="N",
                   help="most browsers connected at once (default 16, 1-500)")
    p.add_argument("--away-minutes", type=float, default=5, metavar="N",
                   help="ask \"Are you watching?\" after a page has been hidden "
                        "this long (default 5)")
    p.add_argument("--away-answer-minutes", type=float, default=5, metavar="N",
                   help="... and disconnect it if not answered within this "
                        "(default 5)")
    p.add_argument("--no-narrowband", action="store_true",
                   help="ignore narrowband (H / O / S) subs: skip them on arrival "
                        "so the stack is RGB (+L) only")
    p.add_argument("--keep-poor-frames", action="store_true",
                   help="stack every sub that can be aligned, including cloudy, "
                        "blurred or trailed ones")
    p.add_argument("--no-background", action="store_true",
                   help="disable background/gradient subtraction")
    p.add_argument("--no-auto-wb", action="store_true",
                   help="disable automatic per-channel white balance")
    p.add_argument("--background-box", type=int, default=128,
                   help="background mesh box size in px (default: 128)")
    p.add_argument("--preview-px", type=int, default=1600,
                   help="longest preview edge sent to the browser (a browser "
                        "zoomed in past that is sent the full-size image)")

    for edge in ("top", "bottom", "left", "right"):
        p.add_argument(f"--crop-{edge}", type=int, default=0, metavar="N",
                       help=f"trim N rows/columns off the {edge} of every raw "
                            "frame (a permanently bad sensor edge)")

    # set by the control service: exit when its pipe to us closes (it quit,
    # crashed or was killed), so a stacker is never left running unattended
    p.add_argument("--exit-with-launcher", action="store_true",
                   help=argparse.SUPPRESS)
    p.add_argument("-v", "--verbose", action="store_true", help="chatty logging")
    return p


VIEWERS_MARKER = "@@viewers "          # the launcher watches for lines starting with this
ACTIVITY_MARKER = "@@activity "        # ... and this: what is being built ("" = nothing)


LIMIT_MARKER = "@@max_viewers "         # launcher -> server: change the viewer limit
IDLE_MARKER = "@@away "                 # ... and the two "watching?" times (minutes)
MESSAGE_MARKER = "@@message "           # server -> launcher: the host's banner (JSON)


def apply_launcher_command(stacker: LiveStacker, line: str) -> None:
    """One line from the launcher: '@@max_viewers N' changes the viewer limit live,
    '@@away ASK ANSWER' the "Are you watching?" times. Anything else (or a bad
    number) is ignored."""
    if line.startswith(IDLE_MARKER):
        try:
            ask, answer = (float(x) for x in line[len(IDLE_MARKER):].split())
        except ValueError:
            return
        stacker.set_idle(ask * 60, answer * 60)
        logging.getLogger("livestacker").info(
            "away times are now %g and %g minutes", ask, answer)
        return
    if line.startswith(LIMIT_MARKER):
        try:
            stacker.set_max_viewers(int(line[len(LIMIT_MARKER):].strip()))
        except ValueError:
            return
        logging.getLogger("livestacker").info(
            "viewer limit is now %d", stacker.max_viewers)


def _watch_launcher(stacker: LiveStacker) -> None:
    """Read commands from the launcher on stdin until it goes away, then exit. The
    launcher keeps the write end of our stdin open for as long as it lives; the OS
    closes it when the launcher goes away however it goes (quit, crash, kill -9),
    which is what makes this work where a signal handler or `atexit` would not."""
    try:
        for line in sys.stdin:
            apply_launcher_command(stacker, line)
    except Exception:
        pass
    logging.getLogger("livestacker").info("launcher is gone: stopping")
    os._exit(0)


class _CalibrationFailed(Exception):
    def __init__(self, kind: str, reason: Exception):
        super().__init__(f"--{kind} {reason}")
        self.kind, self.reason = kind, reason


def _calibration_error(kind: str, exc: Exception) -> None:
    """Say why a --bias / --dark / --flat couldn't be loaded. Short lines, each
    marked "error:", because the control page's log picks those out."""
    lines = [f"--{kind} {exc}"]
    if isinstance(exc, DebayeredError):
        lines += [
            f"A {kind} has to be applied to the raw data, before it becomes colour.",
            f"Choose the folder of raw {kind} frames (.cr2 / .cr3, or Bayer FITS) instead:",
            f"control page: Master {kind} -> Choose...   The stacker combines them itself.",
        ]
    for line in lines:
        for part in textwrap.wrap(line, 90, break_long_words=False, break_on_hyphens=False):
            print(f"error: {part}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or "--control" in argv:
        # the web control page (also what no arguments means): its own few options
        from .control import main as run_control
        return run_control([a for a in argv if a != "--control"])

    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # our own package always logs at INFO so the session is followable
    logging.getLogger("livestacker").setLevel(logging.INFO)

    cfg = StackConfig(
        narrowband_enabled=not args.no_narrowband,
        osc_debayer=args.osc_debayer,
        object_name=args.object_name.strip()[:120],
        background_enabled=not args.no_background,
        auto_white_balance=not args.no_auto_wb,
        background_box=args.background_box,
        preview_max_px=args.preview_px,
        hot_pixel_enabled=not args.no_hot_pixel,
        hot_pixel_sigma=args.hot_pixel_sigma,
        sigma_clip_enabled=not args.no_sigma_clip,
        sigma_clip_kappa=args.sigma_clip_kappa,
        skip_poor=not args.keep_poor_frames,
        crop_top=args.crop_top, crop_bottom=args.crop_bottom,
        crop_left=args.crop_left, crop_right=args.crop_right,
    )

    # look at the calibration files now (headers only), so a wrong choice is
    # reported at once; the actual loading happens once the server is up
    for kind in ("bias", "dark", "flat"):
        path = getattr(args, kind)
        if path:
            try:
                check_calibration(path)
            except (OSError, ValueError) as exc:
                _calibration_error(kind, exc)
                return 2

    def load_calibration() -> Calibrator:
        kind = "bias"
        try:
            master_bias = load_bias(args.bias) if args.bias else None
            kind = "dark"
            master_dark = load_dark(args.dark, master_bias) if args.dark else None
            kind = "flat"
            flats = build_flats(args.flat, master_bias) if args.flat else None
        except (OSError, ValueError) as exc:
            raise _CalibrationFailed(kind, exc) from exc
        return Calibrator(cfg, master_dark, flats, master_bias)

    # The password comes from the environment, not a flag, so it never shows up
    # in a process listing or the logged command line.
    password = os.environ.get("LIVESTACK_PASSWORD", "")
    host_password = os.environ.get("LIVESTACK_HOST_PASSWORD", "")
    if host_password and host_password == password:
        print("error: the host password must differ from the viewer password, or "
              "every viewer would be the host.", file=sys.stderr)
        return 2
    needs_loading = bool(args.bias or args.dark or args.flat)
    stacker = LiveStacker(cfg, args.host, args.ws_port, args.web_port,
                          None if needs_loading else Calibrator(cfg),
                          password=password, max_viewers=args.max_viewers,
                          host_password=host_password,
                          setup=load_calibration if needs_loading else None)
    stacker.set_idle(args.away_minutes * 60, args.away_answer_minutes * 60)
    # the host's message from before a restart, handed back by the control service
    stacker.restore_message(os.environ.get("LIVESTACK_MESSAGE", ""))
    if password:
        logging.getLogger("livestacker").info("password protection is ON")
    if host_password:
        logging.getLogger("livestacker").info("host sign-in is ON")

    # claim the ports before anything starts: if they are taken (another stacker
    # is running) say so and stop, rather than run half-working beside it
    try:
        stacker.bind()
    except OSError as exc:
        print(f"error: {exc}\nStop the other one, or pick different ports "
              f"(--web-port / --ws-port).", file=sys.stderr)
        return 2

    if args.watch:
        source = WatchSource(args.watch, stacker.submit_file,
                             catch_up=not args.no_catch_up)
    else:
        source = ReplaySource(args.replay, stacker.submit_file,
                              interval=args.interval, limit=args.limit)

    if args.exit_with_launcher:
        threading.Thread(target=_watch_launcher, args=(stacker,), daemon=True).start()
        # tell the launcher how many browsers are connected (a line it reads and
        # does not show in its log)
        stacker.on_viewers = lambda n: print(
            f"{VIEWERS_MARKER}{n} {stacker.watching()}", flush=True)
        # ... the host's message, so it can be handed back after a restart
        stacker.on_message = lambda m: print(
            f"{MESSAGE_MARKER}{json.dumps(m)}", flush=True)
        # ... and what it is busy building
        stacker.on_activity = lambda t: print(f"{ACTIVITY_MARKER}{t}", flush=True)

    try:
        source.start()
    except (NotADirectoryError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        asyncio.run(stacker.run())
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        stacker.shutdown()
    if stacker.setup_error is not None:
        failed = stacker.setup_error
        if isinstance(failed, _CalibrationFailed):
            _calibration_error(failed.kind, failed.reason)
        else:
            print(f"error: could not load the calibration: {failed}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
