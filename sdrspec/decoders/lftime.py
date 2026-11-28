"""DCF77 (77.5 kHz, Germany), MSF (60 kHz, UK) and JJY (40/60 kHz, Japan) time codes.

All three key the carrier at the start of every second; tune in CW (or USB)
so the carrier is an audio tone (found automatically).  Pulses are grouped
per second and classified by station:

  DCF77  carrier reduced 0.1 s = 0, 0.2 s = 1; no reduction in second 59
         (minute mark).  Bits announce the *next* minute in CET/CEST.
  MSF    carrier off 0.1 s, then bit A (0.1-0.2 s) and bit B (0.2-0.3 s);
         off 0.5 s = minute marker.  Announces the next minute in GMT/BST.
  JJY    carrier high for 0.8 s = 0, 0.5 s = 1, 0.2 s = marker; markers at
         seconds 0, 9, 19 ... 59 as for WWVB.  Current minute in JST (UTC+9).
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np

from .common import Decoder, FrameError, PulseDetector, ToneEnvelope, digit, tape

UTC = dt.timezone.utc


def _bits(f, positions):
    out = []
    for p in positions:
        if f[p] not in ("0", "1"):
            raise FrameError(f"bit {p} unreadable")
        out.append(int(f[p]))
    return out


def _parity_even(f, positions):
    return sum(_bits(f, positions)) % 2 == 0


class _KeyedDecoder(Decoder):
    """Common machinery: carrier tone -> envelope -> pulses -> per-second symbols."""

    active_low = True
    lead_widths: tuple = ()       # widths of pulses that start exactly on the second

    def __init__(self, emit, fs: float = 12000.0, tone_hz: float = 0.0):
        super().__init__(emit, fs)
        self.auto = not tone_hz
        self.env = ToneEnvelope(fs, tone_hz or 1000.0, lp_hz=20.0)
        self.det = PulseDetector(self.env.rate, active_low=self.active_low)
        self.phase = None
        self.vec = None
        self.cur = None
        self.pulses: dict[int, list] = {}
        self.syms: dict[int, str] = {}
        self.minute_s0 = None
        self._acq, self._acq_n, self._next_acq = [], 0, 0

    def feed(self, x, t_end):
        if not len(x):
            return
        self._clock(len(x), t_end)
        if self.auto:
            self._tone_search(x)
        for t0, w in self.det.process(self.env.process(x)):
            self._pulse(t0, w)

    def _pulse(self, t, w):
        lead = any(abs(w - lw) < 0.06 for lw in self.lead_widths)
        if self.phase is None:
            if not lead:
                return
            self.phase = t % 1.0
        sec = math.floor(t - self.phase + 0.3)
        off = t - self.phase - sec
        if lead and abs(off) < 0.08:
            z = complex(math.cos(2 * math.pi * t), math.sin(2 * math.pi * t))
            self.vec = z if self.vec is None else 0.9 * self.vec + 0.1 * z
            self.phase = (math.atan2(self.vec.imag, self.vec.real) / (2 * math.pi)) % 1.0
        if self.cur is not None and sec > self.cur:
            for s in range(self.cur, sec):
                if s >= sec - 120:
                    self._finish(s)
        if self.cur is None or sec >= self.cur:
            self.cur = sec
            self.pulses.setdefault(sec, []).append((off, w))

    def _finish(self, s):
        sym = self.classify(self.pulses.pop(s, []))
        self.syms[s] = sym
        for k in [k for k in self.syms if k < s - 200]:
            del self.syms[k]
        pos = (s - self.minute_s0) % 60 if self.minute_s0 is not None else None
        self.emit("bit", (pos, sym, 0.0))
        self.on_symbol(s, sym)

    def _tone_search(self, x):
        if self.n < self._next_acq:
            return
        self._acq.append(x)
        self._acq_n += len(x)
        if self._acq_n < 4 * self.fs:
            return
        a = np.concatenate(self._acq)
        self._acq, self._acq_n = [], 0
        self._next_acq = self.n + int(30 * self.fs)
        p = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
        f = np.fft.rfftfreq(len(a), 1 / self.fs)
        band = np.flatnonzero((f > 150) & (f < 3500))
        k = band[np.argmax(p[band])]
        if 10 * np.log10(p[k] / (np.median(p[band]) + 1e-30)) < 15:
            self.emit("status", "no clear carrier tone")
            return
        y0, y1, y2 = np.log(p[k - 1:k + 2] + 1e-30)
        fk = f[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (f[1] - f[0])
        if abs(fk - self.env.tone) > 1.0:
            self.env.set_tone(fk)
            self.emit("status", f"carrier tone at {fk:.1f} Hz")

    def _report(self, utc, local_text, f, extra=""):
        text = f"{utc:%Y-%m-%d %H:%M} UTC  ({local_text}){extra}"
        self.emit("frame", dict(text=text, utc=utc, bits=tape(f)))

    def classify(self, plist) -> str:
        raise NotImplementedError

    def on_symbol(self, s, sym):
        raise NotImplementedError


# ------------------------------------------------------------------------------- DCF77

def decode_dcf77_frame(f: list) -> dict:
    """f[0..58]; returns the time of the minute that starts after second 59."""
    if f[0] != "0" or f[20] != "1":
        raise FrameError("start bits wrong (bit 0 must be 0, bit 20 must be 1)")
    minute = digit(f, [(21, 1), (22, 2), (23, 4), (24, 8)]) + 10 * digit(f, [(25, 1), (26, 2), (27, 4)], 5)
    hour = digit(f, [(29, 1), (30, 2), (31, 4), (32, 8)]) + 10 * digit(f, [(33, 1), (34, 2)], 2)
    day = digit(f, [(36, 1), (37, 2), (38, 4), (39, 8)]) + 10 * digit(f, [(40, 1), (41, 2)], 3)
    dow = digit(f, [(42, 1), (43, 2), (44, 4)], 7)
    month = digit(f, [(45, 1), (46, 2), (47, 4), (48, 8)]) + 10 * digit(f, [(49, 1)], 1)
    year = 2000 + digit(f, [(50, 1), (51, 2), (52, 4), (53, 8)]) + 10 * digit(f, [(54, 1), (55, 2), (56, 4), (57, 8)])
    if not (_parity_even(f, range(21, 29)) and _parity_even(f, range(29, 36)) and _parity_even(f, range(36, 59))):
        raise FrameError("parity error")
    cest, cet = f[17] == "1", f[18] == "1"
    if cest == cet:
        raise FrameError("CET/CEST bits inconsistent")
    try:
        local = dt.datetime(year, month, day, hour, minute)
    except ValueError as e:
        raise FrameError(str(e)) from e
    if minute > 59 or hour > 23 or not 1 <= dow <= 7:
        raise FrameError("out of range")
    utc = (local - dt.timedelta(hours=2 if cest else 1)).replace(tzinfo=UTC)
    return dict(utc=utc, local=local, zone="CEST" if cest else "CET", dst_change=f[16] == "1",
                leap_second=f[19] == "1")


class DCF77Decoder(_KeyedDecoder):
    name = "DCF77"
    active_low = True
    lead_widths = (0.1, 0.2)

    def classify(self, plist):
        if not plist:
            return "M"
        off, w = plist[0]
        if abs(off) > 0.08 or len(plist) > 1:
            return "?"
        return "0" if abs(w - 0.1) < 0.05 else ("1" if abs(w - 0.2) < 0.05 else "?")

    def on_symbol(self, s, sym):
        if sym != "M":
            return
        self.minute_s0 = s + 1
        f = [self.syms.get(s - 59 + i) for i in range(59)] + ["M"]
        if sum(1 for c in f[:59] if c in ("0", "1")) < 55:
            return
        try:
            r = decode_dcf77_frame(f)
        except FrameError as e:
            self.emit("status", f"frame rejected ({e}): {tape(f)}")
            return
        extra = ("  DST change announced" if r["dst_change"] else "") + \
                ("  leap second announced" if r["leap_second"] else "")
        self._report(r["utc"], f"{r['local']:%H:%M} {r['zone']}", f, extra)


# ------------------------------------------------------------------------------- MSF

def decode_msf_frame(a: list, b: list) -> dict:
    """a, b: bit-A / bit-B lists for seconds 0..59 of the previous minute."""
    if [a[i] for i in range(52, 60)] != [0, 1, 1, 1, 1, 1, 1, 0]:
        raise FrameError("minute identifier (A52-A59) wrong")

    def val(bits, weights):
        return sum(w for x, w in zip(bits, weights) if x)

    def dig(pos, weights, mx=9):
        v = val([a[p] for p in pos], weights)
        if v > mx:
            raise FrameError("BCD digit out of range")
        return v
    year = 2000 + 10 * dig(range(17, 21), (8, 4, 2, 1)) + dig(range(21, 25), (8, 4, 2, 1))
    month = 10 * dig([25], (1,), 1) + dig(range(26, 30), (8, 4, 2, 1))
    day = 10 * dig(range(30, 32), (2, 1), 3) + dig(range(32, 36), (8, 4, 2, 1))
    dow = dig(range(36, 39), (4, 2, 1), 6)
    hour = 10 * dig(range(39, 41), (2, 1), 2) + dig(range(41, 45), (8, 4, 2, 1))
    minute = 10 * dig(range(45, 48), (4, 2, 1), 5) + dig(range(48, 52), (8, 4, 2, 1))
    for pb, rng_ in ((54, range(17, 25)), (55, range(25, 36)), (56, range(36, 39)), (57, range(39, 52))):
        if (sum(a[i] for i in rng_) + b[pb]) % 2 != 1:
            raise FrameError("parity error")
    try:
        local = dt.datetime(year, month, day, hour, minute)
    except ValueError as e:
        raise FrameError(str(e)) from e
    bst = b[58] == 1
    dut1 = 0.1 * (sum(b[1:9]) - sum(b[9:17]))
    utc = (local - dt.timedelta(hours=1 if bst else 0)).replace(tzinfo=UTC)
    return dict(utc=utc, local=local, zone="BST" if bst else "GMT", dut1=dut1, bst_soon=b[53] == 1)


class MSFDecoder(_KeyedDecoder):
    name = "MSF"
    active_low = True
    lead_widths = (0.1, 0.2, 0.3, 0.5)

    def classify(self, plist):
        if not plist:
            return "?"
        off, w = plist[0]
        if abs(off) > 0.08:
            return "?"
        if abs(w - 0.5) < 0.07:
            return "M"
        if abs(w - 0.3) < 0.05:
            return "11"
        if abs(w - 0.2) < 0.05:
            return "10"
        if abs(w - 0.1) < 0.05:
            second = [p for p in plist[1:] if abs(p[0] - 0.2) < 0.06 and abs(p[1] - 0.1) < 0.05]
            return "01" if second else "00"
        return "?"

    def on_symbol(self, s, sym):
        if sym != "M":
            return
        prev = self.minute_s0
        self.minute_s0 = s
        if prev is None or s - prev not in (60, 61):
            return
        f = [self.syms.get(prev + i) for i in range(60)]
        if any(c not in ("00", "01", "10", "11") for c in f[1:]):
            bad = sum(c not in ("00", "01", "10", "11") for c in f[1:])
            self.emit("status", f"frame incomplete ({bad} unreadable seconds)")
            return
        a = [0] + [int(c[0]) for c in f[1:]]
        b = [0] + [int(c[1]) for c in f[1:]]
        try:
            r = decode_msf_frame(a, b)
        except FrameError as e:
            self.emit("status", f"frame rejected ({e})")
            return
        bits = ["M"] + ["1" if x else "0" for x in a[1:]]
        self._report(r["utc"], f"{r['local']:%H:%M} {r['zone']}", bits, f"  DUT1 {r['dut1']:+.1f} s")


# ------------------------------------------------------------------------------- JJY

JJY_MARKERS = (0, 9, 19, 29, 39, 49, 59)


def decode_jjy_frame(f: list) -> dict:
    for m in JJY_MARKERS:
        if f[m] != "M":
            raise FrameError(f"no marker at second {m}")
    for i, s in enumerate(f):
        if s == "M" and i not in JJY_MARKERS:
            raise FrameError(f"unexpected marker at {i}")
    minute = 10 * digit(f, [(1, 4), (2, 2), (3, 1)], 5) + digit(f, [(5, 8), (6, 4), (7, 2), (8, 1)])
    hour = 10 * digit(f, [(12, 2), (13, 1)], 2) + digit(f, [(15, 8), (16, 4), (17, 2), (18, 1)])
    doy = (100 * digit(f, [(22, 2), (23, 1)], 3) + 10 * digit(f, [(25, 8), (26, 4), (27, 2), (28, 1)])
           + digit(f, [(30, 8), (31, 4), (32, 2), (33, 1)]))
    year = 2000 + 10 * digit(f, [(41, 8), (42, 4), (43, 2), (44, 1)]) + digit(f, [(45, 8), (46, 4), (47, 2), (48, 1)])
    if sum(_bits(f, [12, 13, 15, 16, 17, 18, 36])) % 2 or sum(_bits(f, [1, 2, 3, 5, 6, 7, 8, 37])) % 2:
        raise FrameError("parity error")
    if minute > 59 or hour > 23 or not 1 <= doy <= 366:
        raise FrameError("out of range")
    jst = dt.datetime(year, 1, 1, hour, minute) + dt.timedelta(days=doy - 1)
    return dict(utc=(jst - dt.timedelta(hours=9)).replace(tzinfo=UTC), local=jst)


class JJYDecoder(_KeyedDecoder):
    name = "JJY"
    active_low = False
    lead_widths = (0.8, 0.5, 0.2)

    def classify(self, plist):
        if not plist:
            return "?"
        off, w = plist[0]
        if abs(off) > 0.08:
            return "?"
        for sym, nominal in (("0", 0.8), ("1", 0.5), ("M", 0.2)):
            if abs(w - nominal) < 0.1:
                return sym
        return "?"

    def on_symbol(self, s, sym):
        if sym != "M":
            return
        if self.syms.get(s - 1) == "M":
            self.minute_s0 = s
        s0 = s - 59
        f = [self.syms.get(s0 + i) for i in range(60)]
        if f[0] != "M" or sum(f[m] == "M" for m in JJY_MARKERS) < 7:
            return
        try:
            r = decode_jjy_frame(f)
        except FrameError as e:   # minutes 15 and 45 carry a Morse ID instead of the year: expected
            self.emit("status", f"frame rejected ({e}): {tape(f)}")
            return
        self._report(r["utc"], f"{r['local']:%H:%M} JST", f)
