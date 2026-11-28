"""WWVB (60 kHz, Fort Collins) amplitude time-code decoder.

Each second the carrier power drops by ~17 dB at the start of the second:
0.2 s = binary 0, 0.5 s = binary 1, 0.8 s = marker.  Markers occur at
seconds 0, 9, 19, 29, 39, 49, 59; the double marker (59, 0) starts a minute.
BCD fields are MSB first.  The frame gives the UTC time at second 0.

Input audio must contain the carrier as a *tone* - e.g. tune the receiver in
CW (or USB) mode so 60 kHz comes out at ~1 kHz.  The tone is found
automatically unless ``tone_hz`` is given.  AGC must be off or slow.
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from .common import (Decoder, FrameError, PulseDetector, SecondTracker, ToneEnvelope, classify,
                     digit, tape)

WIDTHS = {"0": 0.2, "1": 0.5, "M": 0.8}
MARKERS = (0, 9, 19, 29, 39, 49, 59)


def decode_wwvb_frame(f: list) -> dict:
    for m in MARKERS:
        if f[m] != "M":
            raise FrameError(f"no marker at second {m}")
    for i, s in enumerate(f):
        if s == "M" and i not in MARKERS:
            raise FrameError(f"unexpected marker at second {i}")
    minute = 10 * digit(f, [(1, 4), (2, 2), (3, 1)], 5) + digit(f, [(5, 8), (6, 4), (7, 2), (8, 1)])
    hour = 10 * digit(f, [(12, 2), (13, 1)], 2) + digit(f, [(15, 8), (16, 4), (17, 2), (18, 1)])
    doy = (100 * digit(f, [(22, 2), (23, 1)], 3) + 10 * digit(f, [(25, 8), (26, 4), (27, 2), (28, 1)])
           + digit(f, [(30, 8), (31, 4), (32, 2), (33, 1)]))
    year = 2000 + 10 * digit(f, [(45, 8), (46, 4), (47, 2), (48, 1)]) + \
        digit(f, [(50, 8), (51, 4), (52, 2), (53, 1)])
    dut1 = digit(f, [(40, 8), (41, 4), (42, 2), (43, 1)]) / 10.0
    sign = (f[36], f[37], f[38])
    if sign == ("0", "1", "0"):
        dut1 = -dut1
    elif sign != ("1", "0", "1") and dut1 != 0:
        raise FrameError(f"bad DUT1 sign bits {sign}")
    flags = {k: f[i] == "1" for k, i in (("leap_year", 55), ("leap_second", 56))}
    if minute > 59 or hour > 23 or not 1 <= doy <= 366:
        raise FrameError(f"out of range: {hour:02d}:{minute:02d} day {doy}")
    leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    if doy == 366 and not leap:
        raise FrameError("day 366 in a non-leap year")
    utc = dt.datetime(year, 1, 1, hour, minute, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1)
    dst = {("0", "0"): "standard time", ("1", "1"): "DST in effect",
           ("1", "0"): "DST begins today", ("0", "1"): "DST ends today"}.get((f[57], f[58]), "?")
    return dict(utc=utc, doy=doy, dut1=dut1, dst=dst, **flags)


class WWVBDecoder(Decoder):
    name = "WWVB"

    def __init__(self, emit, fs: float = 12000.0, tone_hz: float = 0.0):
        super().__init__(emit, fs)
        self.auto = not tone_hz
        self.env = ToneEnvelope(fs, tone_hz or 1000.0, lp_hz=20.0)
        self.det = PulseDetector(self.env.rate, active_low=True)
        self.trk = SecondTracker()
        self.minute_s0 = None
        self._acq, self._acq_n, self._next_acq = [], 0, 0

    def feed(self, x: np.ndarray, t_end: float):
        if not len(x):
            return
        self._clock(len(x), t_end)
        if self.auto:
            self._tone_search(x)
        for t0, w in self.det.process(self.env.process(x)):
            sym = classify(w, WIDTHS)
            sec = self.trk.add(t0, sym)
            if sym == "M" and self.trk.syms.get(sec - 1) == "M":
                self.minute_s0 = sec
            pos = (sec - self.minute_s0) % 60 if self.minute_s0 is not None else None
            self.emit("bit", (pos, sym, round(w, 3)))
            if sym == "M":
                self._try_frame(sec)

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
        snr_db = 10 * np.log10(p[k] / (np.median(p[band]) + 1e-30))
        if snr_db < 15:
            self.emit("status", f"no clear carrier tone (best {f[k]:.1f} Hz, {snr_db:.0f} dB)")
            return
        y0, y1, y2 = np.log(p[k - 1:k + 2] + 1e-30)
        fk = f[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (f[1] - f[0])
        if abs(fk - self.env.tone) > 1.0:
            self.env.set_tone(fk)
            self.emit("status", f"carrier tone at {fk:.1f} Hz ({snr_db:.0f} dB above noise)")

    def _try_frame(self, sec: int):
        s0 = sec - 59
        f = [self.trk.syms.get(s0 + i) for i in range(60)]
        if f[0] != "M" or sum(f[m] == "M" for m in MARKERS) < 6:
            return
        if self.trk.syms.get(s0 - 1) != "M" and not all(f[m] == "M" for m in MARKERS):
            return
        try:
            r = decode_wwvb_frame(f)
        except FrameError as e:
            self.emit("status", f"frame rejected ({e}): {tape(f)}")
            return
        t_s0 = self.wall(s0 + self.trk.phase())
        clock_err = t_s0 - r["utc"].timestamp()
        text = (f"{r['utc']:%Y-%m-%d %H:%M} UTC  (day {r['doy']:03d})  DUT1 {r['dut1']:+.1f} s  "
                f"{r['dst']}  leap-year={int(r['leap_year'])}  leap-sec-warning={int(r['leap_second'])}")
        self.emit("frame", dict(text=text, bits=tape(f), clock_err=clock_err, **r))
