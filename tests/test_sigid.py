"""Tests for the signal identification (sdrspec.sigid) with synthetic signals at 48 kS/s complex baseband."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from sdrspec import testsignals                      # noqa: E402
from sdrspec.sigid import SignalAnalyzer, FS         # noqa: E402

T0 = 1_800_000_000.0 - (1_800_000_000.0 % 120)


def noise(n, rng):
    return ((rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2)).astype(np.complex64)


def with_noise(sig, snr_db, rng):
    """Scale sig to snr_db (power / noise power in 2.5 kHz) over unit-power noise."""
    p = np.abs(sig) ** 2
    on = float(p[p > 0.05 * p.max()].mean())
    return (sig * np.sqrt(10 ** (snr_db / 10) * 2500.0 / FS / on) + noise(len(sig), rng)).astype(np.complex64)


def tone(f, n):
    return np.exp(2j * np.pi * f * np.arange(n) / FS)


def rtty(secs, rng, baud=45.45, shift=170.0, center=1500.0):
    nsym = int(secs * baud) + 2
    sym = rng.integers(0, 2, nsym)
    idx = np.minimum((np.arange(int(secs * FS)) / (FS / baud)).astype(int), nsym - 1)
    f = np.where(sym[idx] == 1, shift / 2, -shift / 2) + center
    return np.exp(2j * np.pi * np.cumsum(f) / FS)


def cw(secs, rng, wpm=18, f=700.0):
    k = testsignals.cw_keying("CQ CQ CQ DE W1AW W1AW PSE K " * 20, wpm, FS, 0.05, 0.3, rng)[:int(secs * FS)]
    return tone(f, len(k)) * k


def identify(sig, rng, snr=20, secs=20, tune=14.1e6):
    x = with_noise(sig, snr, rng) if sig is not None else noise(int(secs * FS), rng)
    an = SignalAnalyzer(FS, 10000.0)
    chunk = int(0.1 * FS)
    res, nxt = None, 8.0
    for i in range(0, len(x) - chunk + 1, chunk):
        an.push(x[i:i + chunk], T0 + (i + chunk) / FS)
        if (i + chunk) / FS >= nxt:
            nxt += 2.0
            res = an.analyze(tune) or res
    return res


def test_noise_is_not_a_signal():
    res = identify(None, np.random.default_rng(1))
    assert res is not None
    assert "noise" in res["ranking"][0]["name"].lower()


def test_rtty_speed_and_shift():
    rng = np.random.default_rng(2)
    res = identify(rtty(20, rng), rng)
    best = res["ranking"][0]
    assert "RTTY" in best["name"]
    assert abs(res["features"]["baud"]["rate"] - 45.45) < 1.0
    assert abs(res["freq_hz"] - (14.1e6 + 1500.0)) < 30.0            # found although it is not on the tuned frequency
    assert any(lab == "Tone shift" for lab, _ in res["lines"])


def test_cw():
    rng = np.random.default_rng(3)
    res = identify(cw(20, rng), rng)
    assert "CW" in res["ranking"][0]["name"]


def test_ranking_is_sorted_and_normalised():
    rng = np.random.default_rng(4)
    res = identify(rtty(20, rng), rng)
    conf = [r["conf"] for r in res["ranking"]]
    assert conf == sorted(conf, reverse=True)
    assert 0.0 < sum(conf) <= 1.0 + 1e-6
