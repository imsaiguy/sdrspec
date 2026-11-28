"""WWV / WWVH (2.5-25 MHz) BCD time-code decoder.

The time code is sent on a 100 Hz audio sub-carrier (AM).  Each second the
100 Hz tone is on for 0.17 s (binary 0), 0.47 s (binary 1) or 0.77 s
(position marker), starting 30 ms after the second.  Markers are at seconds
9, 19, ... 59, and second 0 carries no pulse (the frame-reference "hole").
BCD fields are LSB first.

Because markers repeat every 10 s, the minute boundary is found by
validating candidate frames; a frame is accepted when it is confirmed by the
second-0 hole, by a consistent next minute, or by the PC clock (+/-2 s).
Use AM mode with the audio low cut below 100 Hz; AGC slow or off.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .common import (Decoder, FrameError, PulseDetector, SecondTracker, ToneEnvelope, classify,
                     digit, tape)

WIDTHS = {"0": 0.17, "1": 0.47, "M": 0.77}
MARKERS = (9, 19, 29, 39, 49, 59)
UNUSED = (1, 8, 14, 18, 24, 27, 28, 34, 42, 43, 44, 45, 46, 47, 48)


def decode_wwv_frame(f: list) -> dict:
    for m in MARKERS:
        if f[m] not in ("M", None):
            raise FrameError(f"no marker at second {m}")
    for i, s in enumerate(f):
        if s == "M" and i not in MARKERS:
            raise FrameError(f"unexpected marker at second {i}")
    if sum(f[i] == "1" for i in UNUSED) >= 3:
        raise FrameError("too many unused bits set")
    year = 2000 + 10 * digit(f, [(51, 1), (52, 2), (53, 4), (54, 8)]) + \
        digit(f, [(4, 1), (5, 2), (6, 4), (7, 8)])
    minute = 10 * digit(f, [(15, 1), (16, 2), (17, 4)], 5) + digit(f, [(10, 1), (11, 2), (12, 4), (13, 8)])
    hour = 10 * digit(f, [(25, 1), (26, 2)], 2) + digit(f, [(20, 1), (21, 2), (22, 4), (23, 8)])
    doy = (100 * digit(f, [(40, 1), (41, 2)], 3) + 10 * digit(f, [(35, 1), (36, 2), (37, 4), (38, 8)])
           + digit(f, [(30, 1), (31, 2), (32, 4), (33, 8)]))
    dut1 = digit(f, [(56, 1), (57, 2), (58, 4)], 7) / 10.0
    if f[50] not in ("0", "1"):
        raise FrameError("DUT1 sign unreadable")
    if f[50] == "0":
        dut1 = -dut1
    if minute > 59 or hour > 23 or not 1 <= doy <= 366:
        raise FrameError(f"out of range: {hour:02d}:{minute:02d} day {doy}")
    leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    if doy == 366 and not leap:
        raise FrameError("day 366 in a non-leap year")
    utc = dt.datetime(year, 1, 1, hour, minute, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1)
    dst = {("0", "0"): "standard time", ("1", "1"): "DST in effect",
           ("1", "0"): "DST begins today", ("0", "1"): "DST ends today"}.get((f[2], f[55]), "?")
    return dict(utc=utc, doy=doy, dut1=dut1, dst=dst, leap_second=f[3] == "1")


class WWVDecoder(Decoder):
    name = "WWV"

    def __init__(self, emit, fs: float = 12000.0):
        super().__init__(emit, fs)
        self.env = ToneEnvelope(fs, 100.0, lp_hz=15.0)
        self.det = PulseDetector(self.env.rate, active_low=False)
        self.trk = SecondTracker()
        self.lock_s0 = None
        self.cands: dict[int, int] = {}      # frame start second -> decoded minute number

    def feed(self, x: np.ndarray, t_end: float):
        if not len(x):
            return
        self._clock(len(x), t_end)
        for t0, w in self.det.process(self.env.process(x)):
            sym = classify(w, WIDTHS)
            sec = self.trk.add(t0, sym)
            pos = (sec - self.lock_s0) % 60 if self.lock_s0 is not None else None
            self.emit("bit", (pos, sym, round(w, 3)))
            if sym == "M":
                self._try_frame(sec)

    def _try_frame(self, sec: int):
        s0 = sec - 59
        syms = self.trk.syms
        f = [syms.get(s0 + i) for i in range(60)]
        if sum(f[m] == "M" for m in MARKERS) < 5:
            return
        locked_here = self.lock_s0 is not None and (s0 - self.lock_s0) % 60 == 0
        try:
            r = decode_wwv_frame(f)
        except FrameError as e:
            if locked_here:
                self.emit("status", f"frame rejected ({e}): {tape(f)}")
            return
        minute_no = int(r["utc"].timestamp() // 60)
        t_s0 = self.wall(s0 + self.trk.phase()) - 0.03     # pulses start 30 ms after the second
        clock_err = t_s0 - r["utc"].timestamp()
        how = None
        if locked_here:
            how = "locked"
        elif self.cands.get(s0 - 60) == minute_no - 1:
            how = "two consecutive frames"
        elif self.lock_s0 is None and f[0] is None and syms.get(s0 - 1) == "M" and f[1] is not None:
            how = "second-0 hole"
        elif self.lock_s0 is None and abs(clock_err) < 2.0:
            how = "PC clock"
        self.cands[s0] = minute_no
        for k in [k for k in self.cands if k < s0 - 200]:
            del self.cands[k]
        if not how:
            self.emit("status", f"candidate frame {r['utc']:%H:%M} UTC, awaiting confirmation")
            return
        if not locked_here:
            self.emit("status", f"minute sync acquired ({how})")
        self.lock_s0 = s0
        text = (f"{r['utc']:%Y-%m-%d %H:%M} UTC  (day {r['doy']:03d})  DUT1 {r['dut1']:+.1f} s  "
                f"{r['dst']}  leap-sec-warning={int(r['leap_second'])}")
        self.emit("frame", dict(text=text, bits=tape(f), clock_err=clock_err, **r))
