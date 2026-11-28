"""WSPR cycle capture + decoding.

Audio (USB, 12 kS/s) is buffered with wall-clock timestamps.  After each even
UTC minute + 116 s the 2-minute cycle is decoded, either by the built-in
decoder (``wspr_native``, default) or by WSJT-X's ``wsprd``
(C:\\WSJT\\wsjtx\\bin\\wsprd.exe) if backend="wsprd".
Signals are expected at 1400-1600 Hz audio, i.e. dial = WSPR frequency.
Your PC clock must be within ~1 s of UTC.
"""
from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave

import numpy as np

from . import wspr_native
from .common import Decoder

CYCLE = 120.0
CAPTURE = 114.0

_LINE = re.compile(r"^\s*(\d{4})\s+(-?\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+(-?\d+)\s+(.*?)\s*$")


def find_wsprd(user_path: str | None = None) -> str | None:
    cands = [user_path, os.environ.get("WSPRD"), shutil.which("wsprd"),
             r"C:\WSJT\wsjtx\bin\wsprd.exe",
             os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "wsjtx", "bin", "wsprd.exe"),
             os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "wsjtx", "bin", "wsprd.exe")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def write_wav12k(path: str, x: np.ndarray, fs: int = 12000):
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) or 1.0
    pcm = np.clip(x / rms * 2000.0, -32767, 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(pcm.tobytes())


def parse_wsprd_output(text: str) -> list[dict]:
    spots = []
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            hhmm, snr, dtv, freq, drift, msg = m.groups()
            spots.append(dict(utc=hhmm, snr=int(snr), dt=float(dtv), freq_mhz=float(freq),
                              drift=int(drift), message=msg))
    return spots


class WsprDecoder(Decoder):
    name = "WSPR"

    def __init__(self, emit, dial_getter, fs: float = 12000.0, backend: str = "native",
                 wsprd_path: str | None = None, deep: bool = False, keep_wav: bool = False,
                 workdir: str | None = None):
        super().__init__(emit, fs)
        self.dial_getter, self.deep, self.keep_wav = dial_getter, deep, keep_wav
        self.exe = find_wsprd(wsprd_path) if backend == "wsprd" else None
        self.workdir = workdir or tempfile.mkdtemp(prefix="sdrspec_wspr_")
        self.buf = np.zeros(0, np.float32)
        self.buf_t0 = None
        self.max_len = int(fs * 260)
        self.done: set[float] = set()
        self.threads: list[threading.Thread] = []
        self.hashes: dict[int, str] = {}       # callsign hashes for type-3 messages
        self.dials: list[tuple[float, float]] = []   # (time, dial Hz) at every dial change (band hopping)
        if backend == "wsprd" and not self.exe:
            emit("status", "wsprd.exe not found - using the built-in WSPR decoder instead")
        who = self.exe or "built-in decoder"
        emit("status", f"WSPR using {who}; waiting for next even minute")

    def feed(self, x: np.ndarray, t_end: float):
        if not len(x):
            return
        t_start = t_end - len(x) / self.fs
        dial = float(self.dial_getter())
        if not self.dials:
            self.dials.append((-math.inf, dial))
        elif dial != self.dials[-1][1]:
            self.dials.append((t_start, dial))
            del self.dials[:-50]
        if self.buf_t0 is None or abs(t_start - (self.buf_t0 + len(self.buf) / self.fs)) > 0.5:
            self.buf, self.buf_t0 = np.zeros(0, np.float32), t_start   # start or discontinuity
        self.buf = np.concatenate((self.buf, x.astype(np.float32)))
        if len(self.buf) > self.max_len:
            cut = len(self.buf) - self.max_len
            self.buf = self.buf[cut:]
            self.buf_t0 += cut / self.fs
        self._check(final=False)

    def flush(self):
        self._check(final=True)

    def _check(self, final: bool):
        if self.buf_t0 is None:
            return
        now = self.buf_t0 + len(self.buf) / self.fs
        need = 112.0 if final else 116.0
        t0 = math.floor((now - need) / CYCLE) * CYCLE
        if t0 in self.done or self.buf_t0 > t0 + 2.0:
            return
        self.done.add(t0)
        # the dial frequency that was in use while this cycle was received (not the current one:
        # with band hopping the radio may already have moved on)
        dial = next((d for t, d in reversed(self.dials) if t <= t0 + 60.0), self.dials[0][1])
        if any(t0 + 1.0 < t < t0 + 112.0 for t, _ in self.dials):
            self.emit("status", f"{time.strftime('%H:%M', time.gmtime(t0))} UTC cycle skipped: "
                                f"the frequency changed during the cycle")
            return
        i0 = int(round((t0 - self.buf_t0) * self.fs))
        n = int(CAPTURE * self.fs)
        seg = np.zeros(n, np.float32)
        a, b = max(i0, 0), min(i0 + n, len(self.buf))
        if b > a:
            seg[a - i0:b - i0] = self.buf[a:b]
        th = threading.Thread(target=self._run, args=(t0, seg, dial), daemon=True)
        th.start()
        self.threads.append(th)

    def _run(self, t0: float, seg: np.ndarray, dial_hz: float):
        hhmm = time.strftime("%H:%M", time.gmtime(t0))
        if not self.exe:
            self._run_native(t0, seg, dial_hz, hhmm)
            return
        path = os.path.join(self.workdir, time.strftime("%y%m%d_%H%M", time.gmtime(t0)) + ".wav")
        write_wav12k(path, seg, int(self.fs))
        cmd = [self.exe, "-f", f"{dial_hz / 1e6:.6f}", "-a", self.workdir] + (["-d"] if self.deep else []) + [path]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=110, cwd=self.workdir,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except Exception as e:
            self.emit("status", f"{hhmm}: wsprd failed: {e}")
            return
        spots = parse_wsprd_output(p.stdout)
        for s in spots:
            s["date"], s["dial_hz"] = time.strftime("%y%m%d", time.gmtime(t0)), dial_hz
            self.emit("spot", s)
        self.emit("status", f"{hhmm} UTC cycle @ {dial_hz / 1e6:.6f} MHz: {len(spots)} spot(s)")
        if not self.keep_wav:
            try:
                os.remove(path)
            except OSError:
                pass

    def _run_native(self, t0: float, seg: np.ndarray, dial_hz: float, hhmm: str):
        if self.keep_wav:
            write_wav12k(os.path.join(self.workdir, time.strftime("%y%m%d_%H%M", time.gmtime(t0)) + ".wav"),
                         seg, int(self.fs))
        t = time.time()
        try:
            spots = wspr_native.decode(seg, dial_hz, hashes=self.hashes,
                                       maxcycles=10000 if self.deep else 2000)
        except Exception as e:
            self.emit("status", f"{hhmm}: decode failed: {e}")
            return
        for s in spots:
            s["utc"] = hhmm.replace(":", "")
            s["date"], s["dial_hz"] = time.strftime("%y%m%d", time.gmtime(t0)), dial_hz
            self.emit("spot", s)
        self.emit("status", f"{hhmm} UTC cycle @ {dial_hz / 1e6:.6f} MHz: {len(spots)} spot(s) "
                            f"[built-in, {time.time() - t:.1f} s]")

    def join(self, timeout: float = 120.0):
        for th in self.threads:
            th.join(timeout)
