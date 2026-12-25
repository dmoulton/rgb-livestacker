"""Leave out subs spoiled by cloud, blur or trailed stars.

Each sub's stars are counted and measured, and compared with the recent subs of
the same filter and exposure, not with fixed numbers: what is normal depends on
the target, the sky and the equipment, and drifts slowly through a night. The
limits were set from about 1,400 real subs, where clear nights lost almost
nothing."""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np
import sep

RECENT = 12              # subs "usual" is judged from
LEARN = 4                # ... and how many before anything is judged
FAINT = 0.4              # fewer than this share of the usual stars: cloud
BLUR = 1.5               # stars this many times their usual size
TRAIL = (1.35, 0.25)     # stars longer than wide: at least this, and this much more
MIN_STARS = 15           # a field with fewer can't be judged by how many there are
# a change that lasts is the new normal, not a passing fault: start learning again
# after this many in a row (long for cloud, which should be kept out)
RELEARN = {"cloud": 30, "blur": 8, "trail": 8}
HOPELESS = 0.2           # (but never learn from this little)


@dataclass
class Quality:
    stars: int
    size: float | None = None        # half-flux radius, pixels
    elongation: float | None = None  # long side / short side


def measure(data: np.ndarray) -> Quality | None:
    """The sub's star count, size and shape; None if it can't be measured."""
    try:
        img = np.ascontiguousarray(data, dtype=np.float32)
        background = sep.Background(img)
        flat = img - background.back()
        found = sep.extract(flat, 5.0 * background.globalrms, minarea=5)
        good = found[found["flag"] == 0]
        if len(good) < 5:
            return Quality(len(found))
        good = good[np.argsort(good["flux"])[::-1][:150]]
        radius, _ = sep.flux_radius(flat, good["x"], good["y"], 6 * good["a"], 0.5,
                                    normflux=good["flux"], subpix=5)
        return Quality(len(found), float(np.median(radius)),
                       float(np.median(good["a"] / np.maximum(good["b"], 1e-3))))
    except Exception:                 # measuring must never lose a sub
        return None


class QualityGate:
    def __init__(self):
        self._recent: dict = {}       # (filter, exposure) -> subs that were stacked
        self._streak: dict = {}       # (filter, exposure) -> (fault, how many in a row)

    def check(self, key, quality: Quality | None) -> str:
        """Why this sub should be left out, or "" to use it."""
        recent = self._recent.get(key)
        if quality is None or recent is None or len(recent) < LEARN:
            return ""
        fault, why, share = self._judge(recent, quality)
        if not fault:
            return ""
        last, count = self._streak.get(key, ("", 0))
        count = count + 1 if fault == last else 1
        if count >= RELEARN[fault] and share >= HOPELESS:
            recent.clear()
            self._streak.pop(key, None)
            return ""
        self._streak[key] = (fault, count)
        return why

    def accept(self, key, quality: Quality | None) -> None:
        """This sub was stacked: it is part of what "usual" means now."""
        if quality is None:
            return
        self._recent.setdefault(key, collections.deque(maxlen=RECENT)).append(quality)
        self._streak.pop(key, None)

    @staticmethod
    def _judge(recent, q: Quality) -> tuple[str, str, float]:
        """(fault or "", what to say, share of the usual star count)."""
        stars = float(np.median([r.stars for r in recent]))
        share = q.stars / stars if stars else 1.0
        if stars >= MIN_STARS and share < FAINT:
            return "cloud", f"only {share:.0%} of the usual stars (cloud?)", share
        sizes = [r.size for r in recent if r.size]
        if q.size and sizes and q.size > BLUR * float(np.median(sizes)):
            times = q.size / float(np.median(sizes))
            return "blur", f"stars {times:.1f}x their usual size (blurred)", share
        shapes = [r.elongation for r in recent if r.elongation]
        if q.elongation and shapes:
            usual = float(np.median(shapes))
            if q.elongation > max(TRAIL[0], usual + TRAIL[1]):
                return "trail", "stars are stretched (trailed)", share
        return "", "", share
