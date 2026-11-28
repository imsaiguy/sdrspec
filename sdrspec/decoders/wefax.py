"""HF weather fax (WEFAX / radiofax) decoder.

Audio (USB, dial = carrier - 1.9 kHz) is FM-demodulated around 1900 Hz:
1500 Hz = black, 2300 Hz = white.  At 120 lines/minute one line is exactly
0.5 s; IOC 576 gives pi*576 = 1810 pixels per line (IOC 288: 905).

Automatic operation (WMO format):
  start tone   300 Hz (IOC 576) / 675 Hz (IOC 288) black-white alternation
  phasing      ~30 s of lines with a 5 % pulse marking the line start
  image        ... until the 450 Hz stop tone (or max_lines)
The phasing lines are used to align the left edge and to measure and
correct slant (sound-card clock error).  Each finished chart is saved as a
PNG.  Without start tones the decoder free-runs and still paints lines.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from scipy import signal

from .common import Decoder


class WefaxDecoder(Decoder):
    name = "FAX"

    def __init__(self, emit, fs: float = 12000.0, lpm: float = 120.0, ioc: int = 576, ppm: float = 0.0,
                 center: float = 1900.0, deviation: float = 400.0, outdir: str | None = None,
                 max_lines: int = 2500):
        super().__init__(emit, fs)
        self.lpm, self.center, self.dev = lpm, center, deviation
        self.ppm = ppm
        self.max_lines = max_lines
        self.outdir = outdir or os.path.join(os.getcwd(), "fax")
        self.set_ioc(ioc)
        self.L_nom = fs * 60.0 / lpm
        self.L = self.L_nom * (1 + ppm * 1e-6)
        self.sos = signal.butter(4, 1100.0, fs=fs, output="sos")
        self.zi = np.zeros((self.sos.shape[0], 2, 2))
        self.ph = 0.0
        self.prev = 1 + 0j
        self.vbuf = np.zeros(0, np.float32)
        self.vbase = 0                       # absolute sample index of vbuf[0]
        self.next_line = 0.0                 # absolute sample index of next line start
        self.state = "free"
        self.tone_hist: list[str] = []
        self.phase_start = None
        self.lines: list[np.ndarray] = []
        self._next_tone_check = 0

    def set_ioc(self, ioc):
        self.ioc = ioc
        self.width = int(round(math.pi * ioc))

    # ------------------------------------------------------------------ input
    def feed(self, x, t_end):
        if not len(x):
            return
        self._clock(len(x), t_end)
        n = np.arange(len(x))
        w = 2 * np.pi * self.center / self.fs
        z = x * np.exp(-1j * (self.ph + w * n))
        self.ph = (self.ph + w * len(x)) % (2 * np.pi)
        y, self.zi = signal.sosfilt(self.sos, np.vstack((z.real, z.imag)), axis=-1, zi=self.zi)
        zc = y[0] + 1j * y[1]
        zz = np.concatenate(([self.prev], zc))
        self.prev = zc[-1]
        f = np.angle(zz[1:] * np.conj(zz[:-1])) * self.fs / (2 * np.pi)
        v = np.clip((f + self.dev) / (2 * self.dev), 0.0, 1.0).astype(np.float32)
        self.vbuf = np.concatenate((self.vbuf, v))
        end = self.vbase + len(self.vbuf)
        while end >= self._next_tone_check:
            self._tone_check(self._next_tone_check)
            self._next_tone_check += int(0.25 * self.fs)
        if self.state in ("free", "image"):
            self._emit_lines(end)
        elif self.state == "phasing" and end >= self.phase_start + 22 * self.L:
            self._align()
            self._emit_lines(end)
        keep_from = int(min(self.next_line, end - 2 * self.fs)) - self.vbase
        if self.state in ("start", "phasing") and self.phase_start is not None:
            keep_from = min(keep_from, int(self.phase_start) - self.vbase)
        keep_from = max(0, min(keep_from, len(self.vbuf) - int(1.2 * self.fs)))
        if keep_from > 0:
            self.vbuf = self.vbuf[keep_from:]
            self.vbase += keep_from

    # ------------------------------------------------------------------ APT tones
    def _tone_check(self, at):
        i1 = at - self.vbase
        i0 = i1 - int(1.0 * self.fs)
        if i0 < 0 or i1 > len(self.vbuf):
            return
        seg = self.vbuf[i0:i1] - np.mean(self.vbuf[i0:i1])
        tot = float(np.sum(seg ** 2)) + 1e-12
        spec = np.abs(np.fft.rfft(seg)) ** 2
        df = self.fs / len(seg)

        def frac(hz):
            k = int(round(hz / df))
            return 2 * float(np.sum(spec[k - 3:k + 4])) / len(seg) / tot
        tone = None
        for name, hz in (("start576", 300.0), ("start288", 675.0), ("stop", 450.0)):
            if frac(hz) > 0.3:
                tone = name
        self.tone_hist = (self.tone_hist + [tone])[-8:]
        recent = self.tone_hist[-4:]
        if self.state in ("free", "image") and recent.count("start576") + recent.count("start288") >= 4:
            ioc = 576 if recent.count("start576") >= recent.count("start288") else 288
            if self.state == "image":
                self._finish("new start tone")
            self.set_ioc(ioc)
            self.state = "start"
            self.emit("status", f"start tone (IOC {ioc}) - new chart")
            self.emit("fax_clear", self.width)
        elif self.state == "start" and all(t is None or t == "stop" for t in self.tone_hist[-2:]):
            self.state = "phasing"
            self.phase_start = at - 0.25 * self.fs
            self.emit("status", "phasing...")
        elif self.state == "image" and recent.count("stop") >= 4:
            self._finish("stop tone")

    # ------------------------------------------------------------------ lines
    def _line_pixels(self, start):
        i = start - self.vbase
        edges = (i + np.arange(self.width + 1) * (self.L / self.width)).astype(np.int64)
        seg = self.vbuf[edges[0]:edges[-1]]
        idx = edges[:-1] - edges[0]
        sums = np.add.reduceat(seg, idx)
        cnt = np.diff(edges)
        return sums / np.maximum(cnt, 1)

    def _emit_lines(self, end):
        if self.next_line < self.vbase:
            self.next_line += math.ceil((self.vbase - self.next_line) / self.L) * self.L
        while self.next_line + self.L <= end:
            px = (self._line_pixels(self.next_line) * 255).astype(np.uint8)
            self.next_line += self.L
            self.emit("fax_line", px)
            if self.state == "image":
                self.lines.append(px)
                if len(self.lines) >= self.max_lines:
                    self._finish("maximum length")

    def _align(self):
        """Measure the phasing pulse: left-edge offset and slant (line period error)."""
        rows, k = [], 0
        while len(rows) < 20:
            rows.append(self._line_pixels(self.phase_start + k * self.L))
            k += 1
        M = np.array(rows)
        W = self.width
        win = max(3, int(0.05 * W))
        prof = M - np.median(M, axis=1, keepdims=True)
        sm = np.real(np.fft.ifft(np.fft.fft(prof, axis=1) * np.fft.fft(np.ones(win) / win, W), axis=1))
        pol = 1.0 if np.mean(sm.max(1)) >= -np.mean(sm.min(1)) else -1.0
        pos = np.argmax(pol * sm, axis=1).astype(float)          # end of pulse (moving sum lags)
        contrast = np.mean(np.max(pol * sm, axis=1)) / (np.std(prof) + 1e-9)
        if contrast < 1.5:
            self.emit("status", "no phasing pulse found - not aligned")
            self.next_line = self.phase_start
            self.state = "image"
            self.lines = []
            return
        pos = np.unwrap(pos * 2 * np.pi / W) * W / (2 * np.pi)
        b, a = np.polyfit(np.arange(len(pos)), pos, 1)
        resid = np.std(pos - (a + b * np.arange(len(pos))))
        if resid > 0.03 * W:
            b = 0.0
            a = float(np.median(pos))
        self.L *= 1 + b / W
        pulse_end = self.phase_start + a * self.L / W                 # absolute sample of pulse end, line 0
        start0 = pulse_end - 0.05 * self.L                            # pulse occupies first 5 % of a line
        k0 = math.ceil((self.phase_start - start0) / self.L)
        self.next_line = start0 + k0 * self.L
        self.ppm = (self.L / self.L_nom - 1) * 1e6
        self.emit("status", f"phasing: aligned, slant correction {self.ppm:+.0f} ppm")
        self.state = "image"
        self.lines = []

    def _finish(self, why):
        n = len(self.lines)
        self.state = "free"
        if n < 20:
            self.lines = []
            return
        os.makedirs(self.outdir, exist_ok=True)
        path = os.path.join(self.outdir, time.strftime("fax_%Y%m%d_%H%M%SZ.png", time.gmtime(self.wall(self.n / self.fs))))
        img = np.array(self.lines)
        try:
            import matplotlib.image as mpimg
            mpimg.imsave(path, img, cmap="gray", vmin=0, vmax=255)
            self.emit("fax_saved", path)
        except Exception as e:
            self.emit("status", f"could not save chart: {e}")
        self.emit("status", f"chart finished ({why}), {n} lines")
        self.lines = []

    def flush(self):
        if self.state == "image":
            self._finish("end of input")
