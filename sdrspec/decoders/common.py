"""Shared pieces for the pulse-width time-code decoders (WWVB, WWV/WWVH)."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy import signal


class Decoder:
    """Base class.  Decoders receive 12 kS/s real audio via ``feed`` and report
    through ``emit(kind, payload)``; kinds are 'status', 'bit', 'frame', 'spot'."""

    name = "decoder"

    def __init__(self, emit: Callable[[str, object], None], fs: float = 12000.0):
        self.emit, self.fs = emit, float(fs)
        self.n = 0                    # samples received
        self.t_offset = None          # wall time of stream sample 0

    def _clock(self, nsamp: int, t_end: float):
        self.n += nsamp
        off = t_end - self.n / self.fs
        if self.t_offset is None or abs(off - self.t_offset) > 1.0:
            self.t_offset = off
        else:
            self.t_offset += 0.02 * (off - self.t_offset)

    def wall(self, stream_t: float) -> float:
        return (self.t_offset or 0.0) + stream_t

    def feed(self, x: np.ndarray, t_end: float):
        raise NotImplementedError

    def flush(self):
        pass

    def close(self):
        pass


class ToneEnvelope:
    """Envelope of a single audio tone: mix to DC, low-pass, decimate to ~100 Hz."""

    def __init__(self, fs: float, tone_hz: float, lp_hz: float, env_rate: float = 100.0):
        self.fs = fs
        self.dec = max(1, int(round(fs / env_rate)))
        self.rate = fs / self.dec
        self.tone = float(tone_hz)
        self.phase = 0.0
        self.sos = signal.butter(4, lp_hz, fs=fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2, 2))
        self.count = 0

    def set_tone(self, hz: float):
        self.tone = float(hz)

    def process(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        w = 2.0 * math.pi * self.tone / self.fs
        ph = self.phase + w * np.arange(n)
        self.phase = (self.phase + w * n) % (2.0 * math.pi)
        z = x * np.exp(-1j * ph)
        y, self.zi = signal.sosfilt(self.sos, np.vstack((z.real, z.imag)), axis=-1, zi=self.zi)
        idx = np.arange((-self.count) % self.dec, n, self.dec)
        self.count += n
        return np.hypot(y[0, idx], y[1, idx])


class PulseDetector:
    """Finds pulses in an envelope with an adaptive, hysteretic threshold.

    active_low=True : pulse = carrier *reduced* (WWVB)
    active_low=False: pulse = tone *present*   (WWV 100 Hz sub-carrier)
    Returns (start_time_s, width_s) in stream time.
    """

    def __init__(self, rate: float, active_low: bool, window_s: float = 8.0):
        self.rate, self.active_low = rate, active_low
        self.hist = np.zeros(0)
        self.maxlen = int(window_s * rate)
        self.idx = 0
        self.active = False
        self.t_start = 0.0
        self.lo = self.hi = 0.0

    def process(self, env: np.ndarray) -> list[tuple[float, float]]:
        self.hist = np.concatenate((self.hist, env))[-self.maxlen:]
        out = []
        if len(self.hist) < 2 * self.rate:
            self.idx += len(env)
            return out
        self.lo, self.hi = np.percentile(self.hist, [5, 95])
        span = self.hi - self.lo
        if span <= 1e-12:
            self.idx += len(env)
            return out
        mid, hy = self.lo + 0.5 * span, 0.1 * span
        for v in env:
            t = self.idx / self.rate
            if self.active_low:
                enter, leave = v < mid - hy, v > mid + hy
            else:
                enter, leave = v > mid + hy, v < mid - hy
            if not self.active and enter:
                self.active, self.t_start = True, t
            elif self.active and leave:
                self.active = False
                out.append((self.t_start, t - self.t_start))
            self.idx += 1
        return out


def classify(width: float, widths: dict[str, float], tol: float = 0.12) -> str:
    sym, nominal = min(widths.items(), key=lambda kv: abs(kv[1] - width))
    return sym if abs(nominal - width) <= tol else "?"


class SecondTracker:
    """Assigns each pulse to an integer 'stream second', tracking the
    fractional-second phase of the transmitter's pulse edges."""

    def __init__(self, keep: int = 200):
        self.syms: dict[int, str] = {}
        self.vec: complex | None = None
        self.keep = keep

    def phase(self) -> float:
        return (math.atan2(self.vec.imag, self.vec.real) / (2 * math.pi)) % 1.0 if self.vec else 0.0

    def add(self, t: float, sym: str) -> int:
        z = complex(math.cos(2 * math.pi * t), math.sin(2 * math.pi * t))
        if sym != "?":
            self.vec = z if self.vec is None else 0.85 * self.vec + 0.15 * z
        ph = self.phase() if self.vec else t % 1.0
        sec = int(round(t - ph))
        self.syms[sec] = sym
        for k in [k for k in self.syms if k < sec - self.keep]:
            del self.syms[k]
        return sec


class FrameError(Exception):
    pass


def digit(frame: list, bits: list[tuple[int, int]], max_value: int = 9) -> int:
    """One BCD digit from (position, weight) pairs, weights 1/2/4/8."""
    d = 0
    for pos, w in bits:
        s = frame[pos]
        if s == "1":
            d += w
        elif s != "0":
            raise FrameError(f"bit {pos} unreadable")
    if d > max_value:
        raise FrameError(f"BCD digit {d} > {max_value} (bits {bits[0][0]}..{bits[-1][0]})")
    return d


def tape(frame: list) -> str:
    """60-symbol frame as text, grouped by 10 seconds."""
    s = "".join(c if c in ("0", "1", "M") else ("_" if c is None else "?") for c in frame)
    return " ".join(s[i:i + 10] for i in range(0, len(s), 10))
