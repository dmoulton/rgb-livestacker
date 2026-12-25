"""Leaving out cloudy, blurred and trailed subs."""

import numpy as np

from livestacker.quality import LEARN, RELEARN, Quality, QualityGate, measure

GOOD = Quality(100, 2.0, 1.08)
KEY = ("R", 30.0)


def _gate(n=LEARN, quality=GOOD):
    gate = QualityGate()
    for _ in range(n):
        gate.accept(KEY, quality)
    return gate


def _stars(n=80, sigma=(1.8, 1.8), seed=1):
    """A sky with `n` stars `sigma` pixels wide (x, y)."""
    rng = np.random.default_rng(seed)
    img = rng.normal(500, 10, (400, 500)).astype(np.float32)
    yy, xx = np.mgrid[-10:11, -10:11]
    star = np.exp(-(xx ** 2 / (2 * sigma[0] ** 2) + yy ** 2 / (2 * sigma[1] ** 2)))
    for x, y in zip(rng.integers(20, 480, n), rng.integers(20, 380, n)):
        img[y - 10:y + 11, x - 10:x + 11] += 3000 * star
    return img


def test_measuring_stars():
    sharp, soft = measure(_stars()), measure(_stars(sigma=(3.6, 3.6)))
    trailed = measure(_stars(sigma=(3.6, 1.8)))
    assert sharp.stars > 50 and sharp.elongation < 1.2
    assert soft.size > 1.6 * sharp.size
    assert trailed.elongation > 1.5
    assert measure(np.full((200, 200), 100.0)).stars == 0


def test_each_fault_is_named_and_good_subs_pass():
    gate = _gate()
    assert gate.check(KEY, GOOD) == ""
    assert gate.check(KEY, Quality(65, 2.6, 1.2)) == ""        # ordinary variation
    assert "cloud" in gate.check(KEY, Quality(30, 2.0, 1.1))
    assert "blurred" in gate.check(KEY, Quality(100, 3.2, 1.1))
    assert "trailed" in gate.check(KEY, Quality(100, 2.0, 1.5))


def test_nothing_is_judged_until_there_is_something_to_compare_with():
    bad = Quality(1, 9.0, 3.0)
    assert _gate(LEARN - 1).check(KEY, bad) == ""
    assert _gate().check(("G", 30.0), bad) == ""       # another filter
    assert _gate().check(("R", 5.0), bad) == ""        # another exposure
    assert _gate().check(KEY, None) == ""
    assert _gate(quality=Quality(8, 2.0, 1.1)).check(KEY, Quality(2, 2.0, 1.1)) == ""


def test_a_slow_change_is_followed():
    gate = _gate()
    stars = 100.0
    while stars > 20:
        stars *= 0.9
        q = Quality(int(stars), 2.0, 1.08)
        assert gate.check(KEY, q) == ""
        gate.accept(KEY, q)


def test_a_lasting_change_becomes_normal_but_slowly_for_cloud():
    for fault, quality in (("blur", Quality(100, 3.4, 1.1)), ("cloud", Quality(30, 2.0, 1.1))):
        gate = _gate()
        skipped = 0
        while gate.check(KEY, quality):
            skipped += 1
        assert skipped == RELEARN[fault] - 1
    gate = _gate()                                     # thick cloud is never normal
    assert all(gate.check(KEY, Quality(5, 2.0, 1.1)) for _ in range(100))


def test_one_good_sub_ends_a_run_of_bad_ones():
    gate = _gate()
    blurred = Quality(100, 3.4, 1.1)
    for _ in range(3):
        for _ in range(RELEARN["blur"] - 1):
            assert gate.check(KEY, blurred)
        gate.accept(KEY, GOOD)
