"""HD Radio (NRSC-5) reception through the open-source ``nrsc5`` decoder (nrsc5.exe).

sdrspec does not decode the digital OFDM signal itself.  It mixes the tuned station to baseband,
resamples to the 744 187.5 S/s that nrsc5 expects for FM, and pipes 16-bit I/Q to
``nrsc5 -r - --iq-input-format cs16``.  nrsc5 writes the decoded audio (raw 16-bit stereo PCM) to
stdout and its log (station name, title, artist, sync, BER/MER) to stderr; both are read here.

The audio that reaches the speaker is made by HDBlender (hdblend.py): the digital audio lined up with
the analog, with lost packets filled from the analog.
"""
from __future__ import annotations

import collections
import os
import queue
import re
import shutil
import subprocess
import threading
import time

import numpy as np

from .dsp import Mixer, StreamResampler
from .hdblend import HDBlender
from .sources import AudioOutput

HD_IQ_FS = 744187.5          # nrsc5's cs16 sample rate for FM
HD_AUDIO_FS = 44100.0        # nrsc5 raw audio: 16-bit little-endian stereo
HD_MIN_FS = 700e3            # the digital sidebands reach about +-200 kHz from the carrier
CREATE_NO_WINDOW = 0x08000000


def find_nrsc5(user_path: str | None = None) -> str | None:
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [user_path, os.environ.get("NRSC5"), os.path.join(here, "nrsc5.exe"),
             os.path.join(here, "nrsc5", "nrsc5.exe"), shutil.which("nrsc5"),
             r"C:\msys64\mingw64\bin\nrsc5.exe", r"C:\nrsc5\nrsc5.exe"]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


_RE_STATION = re.compile(r"Station name:\s*(.+)", re.I)
_RE_TITLE = re.compile(r"\bTitle:\s*(.+)", re.I)
_RE_ARTIST = re.compile(r"\bArtist:\s*(.+)", re.I)
_RE_LOGGED = re.compile(r"^(Audio program \d|Slogan:|Message:|Station location:)")
_RE_BER = re.compile(r"\bBER:\s*([0-9.eE+-]+)")
_RE_MER = re.compile(r"\bMER:\s*([0-9.]+)\s*dB(?:\s*\(lower\))?(?:,\s*([0-9.]+)\s*dB)?")


class HDRadio:
    """One nrsc5 process fed with I/Q blocks.  Create, call feed() per block, close() when done."""

    def __init__(self, exe: str, fs_in: float, program: int, emit, audio_device=None, volume=lambda: 0.5,
                 audio_factory=None):
        self.exe, self.fs_in, self.program, self.emit = exe, float(fs_in), int(program), emit
        self.audio_device, self.volume = audio_device, volume
        self.audio_factory = audio_factory or AudioOutput
        self.info = dict(synced=False, station="", title="", artist="", ber=None, mer=None,
                         hd_audio=False, lead_s=None, filled_pct=0.0)
        self._seen: set = set()
        self.dead = False
        self.raw = collections.deque(maxlen=300)      # last nrsc5 log lines, for debugging
        self.dropped = 0
        self.last_audio = 0.0
        # HD1 has an analog twin: line the two up and fill lost packets from the analog.  HD2..HD4 play straight.
        self.blender = HDBlender(self.program == 0, self.audio_factory, audio_device, volume, self.info, emit)
        self._q: queue.Queue = queue.Queue(maxsize=40)
        self._closing = False
        cmd = [exe, "-r", "-", "--iq-input-format", "cs16", "-o", "-", "-t", "raw", "-l", "2",
               str(self.program)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0,
                                     creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
        self._threads = [threading.Thread(target=t, daemon=True, name=f"sdrspec-hd-{t.__name__}")
                         for t in (self._writer, self._audio_reader, self._log_reader)]
        for t in self._threads:
            t.start()
        emit("status", f"HD Radio: started nrsc5 (HD{self.program + 1})")

    # ------------------------------------------------------------------ input
    def feed(self, iq: np.ndarray, offset_hz: float):
        """Queue a block of I/Q (centre = radio centre); offset_hz is the station's offset from it."""
        try:
            self._q.put_nowait((iq, float(offset_hz)))
        except queue.Full:
            self.dropped += len(iq)

    def _writer(self):
        mixer = Mixer(self.fs_in)
        rs = StreamResampler(self.fs_in, HD_IQ_FS)
        power = None
        while not self._closing:
            try:
                iq, off = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            x = rs.process(mixer.process(iq, off))
            if not len(x):
                continue
            p = float(np.mean(x.real ** 2 + x.imag ** 2)) + 1e-20
            power = p if power is None else 0.9 * power + 0.1 * p      # slow AGC: keep ~15% of full scale
            scale = 0.15 * 32767.0 / np.sqrt(power)
            out = np.empty(2 * len(x), np.int16)
            out[0::2] = np.clip(x.real * scale, -32767, 32767)
            out[1::2] = np.clip(x.imag * scale, -32767, 32767)
            try:
                self.proc.stdin.write(out.tobytes())
            except (OSError, ValueError):
                break

    # ------------------------------------------------------------------ output
    def audio_active(self) -> bool:
        """True while the digital audio is being played (lined up with the analog / streaming)."""
        return self.info["hd_audio"] and (time.monotonic() - self.last_audio) < 1.0

    def push_analog(self, raw: np.ndarray, play: bool):
        """The engine hands over each block of analog FM audio; the blender mixes and plays the result."""
        try:
            self.blender.push_analog(raw, play)
        except Exception as e:                       # e.g. no audio device: switch HD off, tell the user
            if not self.dead:
                self.dead = True
                self.emit("error", f"HD Radio audio output: {e}")

    def _audio_reader(self):
        while True:
            try:
                data = self.proc.stdout.read(4096)
            except (OSError, ValueError):
                break
            if not data:
                break
            data = data[:len(data) // 4 * 4]
            if not data:
                continue
            self.last_audio = time.monotonic()
            self.blender.push_hd(np.frombuffer(data, "<i2").reshape(-1, 2).astype(np.float32) / 32768.0)
            if self.program != 0 and not self.info["hd_audio"]:      # HD2..HD4 play straight away
                self.info["hd_audio"] = True
                self.emit("hd_info", dict(self.info))
        self._on_exit()

    def _log_reader(self):
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            self.raw.append(line)
            self._parse(line)

    def _parse(self, line: str):
        if not line:
            return
        i = self.info
        m_ber, m_mer = _RE_BER.search(line), _RE_MER.search(line)
        if m_ber or m_mer:                                   # quality figures arrive every second: not logged
            try:
                if m_ber:
                    i["ber"] = float(m_ber.group(1))
                if m_mer:
                    vals = [float(v) for v in m_mer.groups() if v]
                    i["mer"] = sum(vals) / len(vals)
                    i["filled_pct"] = round(self.blender.stats()["filled_pct"], 1)
                    self.emit("hd_info", dict(i))            # refresh the signal-quality display
            except ValueError:
                pass
            return
        low = line.lower()
        if "lost synchronization" in low:
            i["synced"] = False
            self.emit("status", "HD Radio: lost sync")
        elif "synchronized" in low:
            i["synced"] = True
            self.emit("status", "HD Radio: digital signal found (synchronized)")
        else:
            for key, rx in (("station", _RE_STATION), ("title", _RE_TITLE), ("artist", _RE_ARTIST)):
                m = rx.search(line)
                if m:
                    val = m.group(1).strip()
                    if i[key] == val:                        # nrsc5 repeats these every second
                        return
                    i[key] = val
                    break
            else:
                # everything else (bit rate, CRC counts, data services ...) stays in self.raw; only
                # a few informative lines are logged, each once
                text = re.sub(r"^\d\d:\d\d:\d\d\s+", "", line)
                if _RE_LOGGED.search(text) and text not in self._seen:
                    self._seen.add(text)
                    self.emit("status", f"HD Radio: {text}")
                return
        self.emit("hd_info", dict(i))

    def _on_exit(self):
        if self._closing or self.dead:
            return
        self.dead = True
        code = self.proc.poll()
        self.emit("error", f"nrsc5 stopped (exit code {code}). HD Radio decoding is switched off.")

    # ------------------------------------------------------------------ shutdown
    def close(self):
        self._closing = True
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(2.0)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        for t in self._threads:
            t.join(1.0)
        self.blender.close()
