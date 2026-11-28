"""Wide-band scan: step the receiver across a frequency range and stitch the spectra.

The radio only sees ``fs`` Hz at a time.  A sweep tunes to a series of centre frequencies,
averages a few FFTs at each one, keeps the clean central part of every capture and lays the
pieces side by side, giving one spectrum far wider than the sample rate.

``Sweep`` is the pure signal-processing part; the Engine does the retuning.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal


class Sweep:
    def __init__(self, fs: float, f_lo: float, f_hi: float, nfft: int = 4096, dwell_s: float = 0.1,
                 settle_s: float = 0.2, usable: float = 0.75):
        if f_hi <= f_lo:
            raise ValueError("scan stop frequency must be above the start frequency")
        self.fs, self.nfft, self.f_lo = float(fs), int(nfft), float(f_lo)
        self.df = self.fs / self.nfft
        self.kstep = max(2, int(self.nfft * usable) // 2 * 2)     # bins kept from each capture
        self.step = self.kstep * self.df
        self.nseg = max(1, math.ceil((f_hi - f_lo) / self.step - 1e-9))
        self.f_hi = self.f_lo + self.nseg * self.step
        self.navg = max(1, int(round(dwell_s * self.fs / self.nfft)))
        self.settle = int(settle_s * self.fs)
        self.win = signal.windows.blackmanharris(self.nfft).astype(np.float32)
        self.norm = 1.0 / float(np.sum(self.win)) ** 2
        self.idx = self.sweep = 0
        self._begin()

    @property
    def npoints(self) -> int:
        return self.nseg * self.kstep

    @property
    def center(self) -> float:
        """Centre frequency to tune to for the current step."""
        return float(round(self.f_lo + (self.idx + 0.5) * self.step))

    def freqs(self) -> np.ndarray:
        return self.f_lo + np.arange(self.npoints) * self.df

    def seconds_per_sweep(self) -> float:
        return self.nseg * (self.settle + self.navg * self.nfft) / self.fs

    def _begin(self):
        self.skip = self.settle                 # samples to throw away after retuning
        self.buf = np.zeros(0, np.complex64)
        self.acc, self.n = None, 0

    def feed(self, x: np.ndarray):
        """Add samples taken at the current step.  Returns that step's piece of the spectrum
        (kstep values in dB, first bin at f_lo + idx * step) once enough have been averaged."""
        if self.skip:
            k = min(self.skip, len(x))
            self.skip -= k
            x = x[k:]
        if not len(x):
            return None
        self.buf = np.concatenate((self.buf, x.astype(np.complex64, copy=False)))
        k = min(len(self.buf) // self.nfft, self.navg - self.n)
        if k:
            segs = self.buf[:k * self.nfft].reshape(k, self.nfft)
            p = np.sum(np.abs(np.fft.fft(segs * self.win, axis=1)) ** 2, axis=0)
            self.acc = p if self.acc is None else self.acc + p
            self.n += k
            self.buf = self.buf[k * self.nfft:]
        if self.n < self.navg:
            return None
        p = np.fft.fftshift(self.acc) / self.n * self.norm
        lo = self.nfft // 2 - self.kstep // 2
        return (10.0 * np.log10(p[lo:lo + self.kstep] + 1e-20)).astype(np.float32)

    def advance(self) -> bool:
        """Move to the next step.  False when the sweep is complete (and wraps to the start)."""
        self.idx += 1
        more = self.idx < self.nseg
        if not more:
            self.idx = 0
            self.sweep += 1
        self._begin()
        return more
