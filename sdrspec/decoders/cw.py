"""CW (Morse code) decoder.

Audio -> tone envelope (auto-tracked pitch, ~80 Hz detection bandwidth) ->
adaptive threshold with squelch and de-glitching -> mark/space durations ->
adaptive speed estimate (dot length from clustering recent marks) -> text.

Timing (PARIS): dot = 1.2/WPM s, dash = 3 dots, element gap = 1, letter gap
= 3, word gap = 7.  Letters are emitted as soon as a letter gap is seen.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .common import Decoder, ToneEnvelope

MORSE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.", "G": "--.", "H": "....",
    "I": "..", "J": ".---", "K": "-.-", "L": ".-..", "M": "--", "N": "-.", "O": "---", "P": ".--.",
    "Q": "--.-", "R": ".-.", "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-", "5": ".....",
    "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    ".": ".-.-.-", ",": "--..--", "?": "..--..", "'": ".----.", "!": "-.-.--", "/": "-..-.",
    "(": "-.--.", ")": "-.--.-", "&": ".-...", ":": "---...", ";": "-.-.-.", "=": "-...-",
    "+": ".-.-.", "-": "-....-", "_": "..--.-", '"': ".-..-.", "$": "...-..-", "@": ".--.-.",
    "<SK>": "...-.-", "<SOS>": "...---...", "<HH>": "........",
}
DECODE = {v: k for k, v in MORSE.items()}


def text_to_elements(text: str):
    """Yield (key_down, units) pairs for `text` (used by the test-signal generator)."""
    words = text.upper().split()
    for wi, w in enumerate(words):
        tokens, i = [], 0
        while i < len(w):
            if w[i] == "<" and ">" in w[i:]:
                j = w.index(">", i)
                tokens.append(w[i:j + 1])
                i = j + 1
            else:
                tokens.append(w[i])
                i += 1
        for ci, tok in enumerate(tokens):
            code = MORSE.get(tok)
            if code is None:
                continue
            for ei, e in enumerate(code):
                yield True, 1 if e == "." else 3
                if ei < len(code) - 1:
                    yield False, 1
            if ci < len(tokens) - 1:
                yield False, 3
        if wi < len(words) - 1:
            yield False, 7


class CWDecoder(Decoder):
    name = "CW"

    def __init__(self, emit, fs: float = 12000.0, tone_hz: float = 0.0, wpm: float = 20.0,
                 squelch_db: float = 14.0):
        super().__init__(emit, fs)
        self.auto = not tone_hz
        self.env = ToneEnvelope(fs, tone_hz or 700.0, lp_hz=40.0, env_rate=200.0)
        self.rate = self.env.rate
        self.hist = np.zeros(0)
        self.maxlen = int(4 * self.rate)
        self.squelch_db = squelch_db
        self.dot = 1.2 / wpm
        self.marks: deque = deque(maxlen=24)
        self.key = False
        self.run = 0          # samples in current (accepted) state
        self.pend = 0         # samples the comparator has disagreed with the state
        self.sym = ""
        self.word_done = True
        self.open = False
        self.snr_db = 0.0
        self._acq, self._acq_n, self._next_acq = [], 0, 0
        self._locked = False
        self._next_info = 0

    # ------------------------------------------------------------------ input
    def feed(self, x: np.ndarray, t_end: float):
        if not len(x):
            return
        self._clock(len(x), t_end)
        if self.auto:
            self._tone_search(x)
        env = self.env.process(x)
        self.hist = np.concatenate((self.hist, env))[-self.maxlen:]
        if len(self.hist) < 0.5 * self.rate:
            return
        lo, hi = np.percentile(self.hist, [20, 95])
        self.snr_db = 20 * np.log10((hi + 1e-20) / (lo + 1e-20))
        was_open = self.open
        self.open = self.snr_db >= (self.squelch_db - (2.0 if was_open else 0.0))
        if not self.open:
            if was_open:
                self._end_of_transmission()
            self._info()
            return
        thr = lo + 0.45 * (hi - lo)
        hy = 0.08 * (hi - lo)
        min_n = max(2, int(0.3 * self.dot * self.rate))
        for v in env:
            raw = v > (thr - hy if self.key else thr + hy)
            if raw != self.key:
                self.pend += 1
                if self.pend >= min_n:
                    self._state_end(self.key, self.run / self.rate)
                    self.key, self.run, self.pend = raw, self.pend, 0
            else:
                self.run += self.pend + 1
                self.pend = 0
            if not self.key:
                gap = self.run / self.rate
                if self.sym and gap > 2.0 * self.dot:
                    self._flush_char()
                if not self.word_done and gap > 5.0 * self.dot:
                    self.emit("text", " ")
                    self.word_done = True
        self._info()

    # ------------------------------------------------------------------ keying
    def _state_end(self, was_key: bool, d: float):
        if not was_key:
            return
        if d > 12 * self.dot and d > 1.0:          # long carrier / tuning: not Morse
            self.sym = ""
            return
        self.marks.append(d)
        self.sym += "." if d < 2.0 * self.dot else "-"
        self._update_speed(d)
        if len(self.sym) > 9:
            self.sym = ""
            self.emit("text", "*")
            self.word_done = False

    def _update_speed(self, d: float):
        m = np.array(self.marks)
        if len(m) >= 6 and m.max() / m.min() >= 2.0:
            c1, c2 = m.min(), m.max()
            for _ in range(6):
                short = m < (c1 + c2) / 2
                if short.all() or not short.any():
                    break
                c1, c2 = m[short].mean(), m[~short].mean()
            if c2 / c1 >= 2.0:
                est = (c1 * short.sum() + c2 / 3 * (~short).sum()) / len(m)
                self.dot = 0.6 * self.dot + 0.4 * est
        else:
            est = d if d < 2.0 * self.dot else d / 3.0
            self.dot = 0.85 * self.dot + 0.15 * est
        self.dot = float(np.clip(self.dot, 0.02, 0.25))     # 60 .. 5 WPM

    def _flush_char(self):
        self.emit("text", DECODE.get(self.sym, "*"))
        self.sym = ""
        self.word_done = False

    def _end_of_transmission(self):
        if self.sym:
            self._flush_char()
        if not self.word_done:
            self.emit("text", " ")
            self.word_done = True
        self.key, self.run, self.pend = False, 0, 0

    def flush(self):
        self._end_of_transmission()

    # ------------------------------------------------------------------ pitch & info
    def _tone_search(self, x):
        """Sliding 1.5 s FFT: every 0.5 s until a tone is found, then every 2 s."""
        self._acq.append(x)
        self._acq_n += len(x)
        keep = int(1.5 * self.fs)
        while self._acq_n - len(self._acq[0]) >= keep:
            self._acq_n -= len(self._acq.pop(0))
        if self.n < self._next_acq or self._acq_n < keep:
            return
        self._next_acq = self.n + int((2.0 if self._locked else 0.5) * self.fs)
        a = np.concatenate(self._acq)[-keep:]
        p = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
        f = np.fft.rfftfreq(len(a), 1 / self.fs)
        band = np.flatnonzero((f > 200) & (f < 2000))
        k = band[np.argmax(p[band])]
        if 10 * np.log10(p[k] / (np.median(p[band]) + 1e-30)) < 15:
            return
        y0, y1, y2 = np.log(p[k - 1:k + 2] + 1e-30)
        fk = f[k] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) * (f[1] - f[0])
        self._locked = True
        if abs(fk - self.env.tone) > 12.0:
            self.env.set_tone(fk)
            self.hist = np.zeros(0)
            self.emit("status", f"CW tone at {fk:.0f} Hz")

    def _info(self):
        if self.n < self._next_info:
            return
        self._next_info = self.n + int(self.fs)
        self.emit("info", dict(wpm=1.2 / self.dot, pitch=self.env.tone, snr_db=self.snr_db, open=self.open))
