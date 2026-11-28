"""Blend HD Radio digital audio with the analog FM audio of the same station.

Why: on a real receiver the two audio streams are not simultaneous (the HD audio runs a few seconds
ahead of the analog), and when the digital signal is weak nrsc5 drops audio packets and outputs exact
digital silence for them (multiples of 2048 samples, ~46 ms each).  Switching between the two
streams would jump the programme by seconds and leave a hole at every lost packet.  So, like a
radio's "blend", this class

  * measures how far the digital audio leads the analog (cross-correlating the loudness envelopes),
  * plays the digital audio delayed to line up with the analog, and
  * fills every lost-packet gap from the analog, with a short crossfade and matched loudness.

Everything runs at 48 kS/s.  The analog audio drives the output clock: each analog block (from the
engine, ~50 ms) produces one output block.  Programmes other than HD1 (HD2..HD4) have no analog
counterpart, so they are played straight (a small jitter buffer, no blending).
"""
from __future__ import annotations

import collections
import threading
import time

import numpy as np
from scipy import signal

from .dsp import StreamResampler

FS = 48000
BIN = 480                     # envelope bin: 10 ms
HIST = FS * 40                # 40 s of HD audio kept
MIN_GAP = 480                 # >= 10 ms of exact silence is a lost packet
PAD = 96                      # widen a gap by 2 ms each side
XF = 240                      # crossfade +-5 ms
MIN_BINS = 1200               # 12 s of both envelopes before trying to align
HD_AUDIO_FS = 44100.0
PASS_LATENCY = FS * 3 // 10   # HD2-HD4: play 0.3 s behind the newest decoded audio
TARGET_RMS = 0.1              # analog loudness when there is no digital audio to match
MIN_LEAD, MAX_LEAD = 0.5, 10.0   # plausible range (s) for how far the digital audio leads the analog


def _bins(x: np.ndarray, left: np.ndarray):
    """Mean power in whole 10 ms bins; returns (bins, leftover samples)."""
    x = np.concatenate((left, x)) if len(left) else x
    nb = len(x) // BIN
    if nb == 0:
        return np.zeros(0), x
    p = (x[:nb * BIN].astype(np.float64) ** 2).reshape(nb, BIN).mean(1)
    return p, x[nb * BIN:]


class HDBlender:
    def __init__(self, blend_analog: bool, audio_factory, device, volume, info: dict, emit):
        self.blend = blend_analog
        self.audio_factory, self.device, self.volume = audio_factory, device, volume
        self.info, self.emit = info, emit
        self.lock = threading.Lock()
        self.rs = [StreamResampler(HD_AUDIO_FS, float(FS)) for _ in range(2)]
        self.h = np.zeros((HIST, 2), np.float32)
        self.hmask = np.zeros(HIST, bool)           # True where the digital audio is a lost-packet gap
        self.h_n = 0                                # HD samples written (48 kS/s)
        self.a_n = 0                                # analog samples seen
        self.h_last = 0.0
        self._run_start = None
        self.a_env: collections.deque = collections.deque(maxlen=4000)
        self.h_env: collections.deque = collections.deque(maxlen=4000)
        self.a_tot = self.h_tot = 0                 # bins ever produced (for absolute bin indices)
        self._a_left = np.zeros(0)
        self._h_left = np.zeros(0)
        self.S: int | None = None                   # analog sample m pairs with HD sample m + S
        self._cand, self._cand_n = None, 0
        self._est_n = 0
        self.last_score = None
        self.a_rms = TARGET_RMS
        self.h_rms = None
        self.g = 1.0
        self.fill_acc = self.tot_acc = 0.0          # recent share of the output taken from analog
        self.out = None
        self._r = None                              # passthrough read pointer
        self.out_frames = 0

    # ------------------------------------------------------------------ HD side
    def push_hd(self, pcm: np.ndarray):
        """pcm: (n, 2) float32 at 44.1 kS/s, straight from nrsc5 (lost packets are exact zeros)."""
        left = self.rs[0].process(np.ascontiguousarray(pcm[:, 0]))
        right = self.rs[1].process(np.ascontiguousarray(pcm[:, 1]))
        n = min(len(left), len(right))
        if not n:
            return
        chunk = np.column_stack((left[:n], right[:n])).astype(np.float32)
        with self.lock:
            pos = self.h_n
            idx = (pos + np.arange(n)) % HIST
            self.h[idx] = chunk
            self.hmask[idx] = False
            z = (np.abs(chunk[:, 0]) + np.abs(chunk[:, 1])) < 2e-4
            self._mark_gaps(z, pos, n)
            self.h_n = pos + n
            self.h_last = time.monotonic()
            nz = ~z
            if nz.mean() > 0.5:                      # loudness of the real (non-gap) audio
                p = float(np.sqrt(np.mean(chunk[nz] ** 2)))
                self.h_rms = p if self.h_rms is None else self.h_rms + (p - self.h_rms) * min(1.0, n / (FS * 3.0))
            if self.blend:
                b, self._h_left = _bins(chunk.mean(1), self._h_left)
                self.h_env.extend(b.tolist())
                self.h_tot += len(b)

    def _mark_gaps(self, z: np.ndarray, pos: int, n: int):
        if self._run_start is not None and not z[0] and pos - self._run_start >= MIN_GAP:
            # the zero run ended exactly at the previous chunk's end: mask its body too
            self._set_mask(self._run_start - PAD, pos + PAD, pos + n)
        edges = np.flatnonzero(np.diff(np.concatenate(([0], z.astype(np.int8), [0]))))
        ongoing = None
        for s, e in zip(edges[0::2], edges[1::2]):
            start = self._run_start if (s == 0 and self._run_start is not None) else pos + s
            end = pos + e
            if end - start >= MIN_GAP:
                self._set_mask(start - PAD, end + PAD, pos + n)
            if e == n:
                ongoing = start
        self._run_start = ongoing

    def _set_mask(self, a: int, b: int, limit: int):
        a = max(a, 0, self.h_n + (limit - self.h_n) - HIST)
        b = min(b, limit)
        if b > a:
            self.hmask[np.arange(a, b) % HIST] = True

    # ------------------------------------------------------------------ analog side
    def push_analog(self, raw: np.ndarray, play: bool):
        """One block of analog FM audio (mono float, 48 kS/s).  Produces and plays one output block."""
        n = len(raw)
        if not n:
            return
        now = time.monotonic()
        with self.lock:
            a0 = self.a_n
            self.a_n += n
            self.a_rms += (float(np.sqrt(np.mean(raw ** 2))) - self.a_rms) * min(1.0, n / (FS * 3.0))
            if self.blend:
                b, self._a_left = _bins(raw, self._a_left)
                self.a_env.extend(b.tolist())
                self.a_tot += len(b)
                if self.a_n - self._est_n >= 2 * FS:          # every 2 s of audio
                    self._est_n = self.a_n
                    self._estimate()
            out = self._compose(raw, a0, n, now)
        if play:
            if self.out is None:
                self.out = self.audio_factory(float(FS), self.device, channels=2)
            self.out.write(out * self.volume())
            self.out_frames += n
        elif self.out is not None:
            self.out.close()
            self.out = None

    def _gain(self, hd_live: bool) -> float:
        target = (self.h_rms / (self.a_rms + 1e-6)) if (hd_live and self.h_rms) else TARGET_RMS / (self.a_rms + 1e-6)
        target = float(np.clip(target, 0.05, 20.0))
        self.g += (target - self.g) * 0.1
        return self.g

    def _compose(self, raw: np.ndarray, a0: int, n: int, now: float) -> np.ndarray:
        hd_live = self.h_n > 0 and (now - self.h_last) < 1.0
        if self.blend:
            g = self._gain(hd_live and self.S is not None)
            a_st = (raw * g)[:, None] * np.ones((1, 2), np.float32)
            if self.S is not None and hd_live:
                lo, hi = a0 + self.S, a0 + self.S + n
                if lo - XF >= max(0, self.h_n - HIST) and hi + XF <= self.h_n:
                    ids = np.arange(lo - XF, hi + XF) % HIST
                    seg = self.h[ids]
                    m = self.hmask[ids].astype(np.float32)
                    w = np.convolve(m, np.ones(2 * XF + 1, np.float32) / (2 * XF + 1), "valid")[:n]
                    w = np.maximum(w, m[XF:XF + n])[:, None]       # fully analog inside a gap
                    self.fill_acc = self.fill_acc * 0.999 + float(w.sum())
                    self.tot_acc = self.tot_acc * 0.999 + n
                    return (w * a_st + (1.0 - w) * seg[XF:XF + n]).astype(np.float32)
            return a_st.astype(np.float32)
        # HD2..HD4: no analog twin; play the decoded audio with a small jitter buffer
        if not hd_live:
            self._r = None
            return np.zeros((n, 2), np.float32)
        if self._r is None or abs((self.h_n - self._r) - PASS_LATENCY) > FS * 0.4:
            self._r = self.h_n - PASS_LATENCY
        lo = max(self._r, self.h_n - HIST)
        if lo + n > self.h_n:
            return np.zeros((n, 2), np.float32)
        out = self.h[np.arange(lo, lo + n) % HIST].copy()
        self._r = lo + n
        return out

    # ------------------------------------------------------------------ alignment
    def _estimate(self):
        if len(self.a_env) < MIN_BINS or len(self.h_env) < MIN_BINS:
            return
        a = np.array(self.a_env, np.float64)
        h = np.array(self.h_env, np.float64)
        bad = h < 1e-9                                  # lost packets: bridge them instead of correlating zeros
        if bad.all():
            return
        if bad.any():
            h[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), h[~bad])
        k = np.ones(5) / 5
        a = np.convolve(np.log10(a + 1e-8), k, "same")
        h = np.convolve(np.log10(h + 1e-8), k, "same")
        a = (a - a.mean()) / (a.std() + 1e-9)
        h = (h - h.mean()) / (h.std() + 1e-9)
        c = signal.fftconvolve(a, h[::-1], mode="full")
        La, Lh = len(a), len(h)
        i = np.arange(len(c))
        d = (Lh - 1) - i                                # analog bin k pairs with HD bin k + d
        overlap = np.minimum(La, Lh - d) - np.maximum(0, -d)
        ok = overlap >= MIN_BINS
        if not ok.any():
            return
        score = np.where(ok, c / np.maximum(overlap, 1), -9.0)
        j = int(np.argmax(score))
        p1 = float(score[j])
        far = np.abs(i - j) > 30
        p2 = float(np.max(np.where(far, score, -9.0)))
        a_base, h_base = self.a_tot - La, self.h_tot - Lh
        Sb = h_base + int(d[j]) - a_base
        self.last_score = (round(p1, 3), round(p2, 3), Sb * BIN / FS)       # for diagnostics
        first = self.S is None
        # music repeats itself, so a chance peak is easy to find: demand a clear, strong winner
        if p1 < (0.5 if first else 0.6) or p1 - p2 < (0.15 if first else 0.2):
            return
        S = Sb * BIN
        lead = (self.h_n - self.a_n - S) / FS
        if not MIN_LEAD <= lead <= MAX_LEAD:            # the digital audio always runs a few seconds ahead
            return
        if self.S is not None and abs(S - self.S) <= 5 * BIN:
            self._cand, self._cand_n = None, 0          # agrees with the current alignment
            return
        # a new alignment (first one, or a move) must be seen in several estimates in a row: a single
        # chance peak would play garbled audio
        if self._cand is not None and abs(S - self._cand) <= 5 * BIN:
            self._cand_n += 1
        else:
            self._cand, self._cand_n = S, 1
        if self._cand_n >= (2 if first else 3):
            self.S, self._cand, self._cand_n = S, None, 0
            if first:
                self.info["hd_audio"] = True
                self.info["lead_s"] = round((self.h_n - self.a_n - S) / FS, 1)   # how far the digital runs ahead
                self.emit("status", "HD Radio: digital audio lined up with the analog; "
                                    "dropouts are now filled from the analog")
                self.emit("hd_info", dict(self.info))

    # ------------------------------------------------------------------ status
    def stats(self) -> dict:
        with self.lock:
            filled = 100.0 * self.fill_acc / self.tot_acc if self.tot_acc > 0 else 0.0
            lag = None if self.S is None else self.S / FS
        return dict(aligned=self.S is not None, S_s=lag, filled_pct=filled, out_frames=self.out_frames)

    def close(self):
        if self.out is not None:
            try:
                self.out.close()
            except Exception:
                pass
            self.out = None
