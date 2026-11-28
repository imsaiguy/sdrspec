"""FSK text modes: RTTY (Baudot/ITA2, asynchronous) and NAVTEX (SITOR-B / CCIR 476).

Shared FSK demodulator: two tone envelopes (mark/space), normalised
discriminator d = (hi - lo) / (hi + lo), auto centre-frequency search.

RTTY  : 5-bit ITA2, start bit + 5 data + 1.5 stop; any baud / shift
        (ham 45.45 Bd / 170 Hz, DWD weather 50 Bd / 450 Hz).  Polarity is
        found automatically by running both and keeping the one whose stop
        bits check out.
NAVTEX: 100 Bd / 170 Hz synchronous, 7-bit CCIR 476 (always four "1" bits),
        each character sent twice (DX, then RX five characters later).  Bit
        clock, character alignment, polarity and DX/RX order are all
        recovered from the signal; messages ZCZC ... NNNN are reported.
"""
from __future__ import annotations

import numpy as np

from .common import Decoder, ToneEnvelope

# ITA2 (international), LSB-first 5-bit codes
ITA2_LTRS = "\x00E\nA SIU\rDRJNFCKTZLWHYPQOBG\x0eMXV\x0f"
ITA2_FIGS = "\x003\n- '87\r$4\x07,!:(5+)2#6019?&\x0e./=\x0f"
LTRS, FIGS = 0x1F, 0x1B

# CCIR 476 (ITU-R M.476): 7-bit codes, exactly four 1s.  code -> (letters, figures)
CCIR476 = {
    0x47: ("A", "-"), 0x72: ("B", "?"), 0x1D: ("C", ":"), 0x53: ("D", "$"), 0x56: ("E", "3"),
    0x1B: ("F", "!"), 0x35: ("G", "&"), 0x69: ("H", "#"), 0x4D: ("I", "8"), 0x17: ("J", "\x07"),
    0x1E: ("K", "("), 0x65: ("L", ")"), 0x39: ("M", "."), 0x59: ("N", ","), 0x71: ("O", "9"),
    0x2D: ("P", "0"), 0x2E: ("Q", "1"), 0x55: ("R", "4"), 0x4B: ("S", "'"), 0x74: ("T", "5"),
    0x4E: ("U", "7"), 0x3C: ("V", "="), 0x27: ("W", "2"), 0x3A: ("X", "/"), 0x2B: ("Y", "6"),
    0x63: ("Z", "+"), 0x78: ("\r", "\r"), 0x6C: ("\n", "\n"), 0x5C: (" ", " "),
}
C476_LTRS, C476_FIGS, C476_ALPHA, C476_BETA, C476_REP, C476_C32 = 0x5A, 0x36, 0x0F, 0x33, 0x66, 0x6A
_VALID476 = {c for c in range(128) if bin(c).count("1") == 4}
assert set(CCIR476) | {C476_LTRS, C476_FIGS, C476_ALPHA, C476_BETA, C476_REP, C476_C32} == _VALID476


class FSKDemod:
    """Audio -> normalised discriminator (+1 = upper tone) at ~16 samples/bit."""

    def __init__(self, fs, baud, shift, center=0.0, emit=None):
        self.fs, self.baud, self.shift = fs, baud, shift
        self.dec = max(1, int(fs / (baud * 16)))
        self.rate = fs / self.dec
        self.sps = self.rate / baud
        self.auto = not center
        self.emit = emit or (lambda *a: None)
        self.locked = False
        self._acq, self._acq_n, self._n, self._next = [], 0, 0, 0
        self._set_center(center or 1500.0)

    def _set_center(self, c):
        self.center = c
        lp = 0.75 * self.baud
        self.lo = ToneEnvelope(self.fs, c - self.shift / 2, lp, self.rate)
        self.hi = ToneEnvelope(self.fs, c + self.shift / 2, lp, self.rate)

    def process(self, x):
        self._n += len(x)
        if self.auto:
            self._search(x)
        lo, hi = self.lo.process(x), self.hi.process(x)
        n = min(len(lo), len(hi))
        lo, hi = lo[:n], hi[:n]
        return (hi - lo) / (hi + lo + 1e-12), hi + lo

    def _search(self, x):
        self._acq.append(x)
        self._acq_n += len(x)
        keep = int(2 * self.fs)
        while self._acq_n - len(self._acq[0]) >= keep:
            self._acq_n -= len(self._acq.pop(0))
        if self._n < self._next or self._acq_n < keep:
            return
        self._next = self._n + int((5.0 if self.locked else 1.0) * self.fs)
        a = np.concatenate(self._acq)[-keep:]
        p = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
        df = self.fs / len(a)
        w = max(1, int(self.baud / 2 / df))
        ps = np.convolve(p, np.ones(2 * w + 1), "same")
        half = int(round(self.shift / 2 / df))
        f = np.arange(len(p)) * df
        idx = np.flatnonzero((f > 300 + self.shift / 2) & (f < 3000 - self.shift / 2))
        score = np.sqrt(ps[idx - half] * ps[idx + half])
        k = idx[np.argmax(score)]
        noise = np.median(ps[idx])
        if min(ps[k - half], ps[k + half]) < 4 * noise:
            return
        c = k * df
        first = not self.locked
        self.locked = True
        if first or abs(c - self.center) > (max(20.0, self.shift * 0.12) if self.locked else 5.0):
            self._set_center(c)
            self.emit("status", f"FSK centre {c:.0f} Hz (tones {c - self.shift / 2:.0f} / {c + self.shift / 2:.0f} Hz)")


# --------------------------------------------------------------------------------- RTTY

class _AsyncFramer:
    def __init__(self, sps, pol, stop_bits):
        self.sps, self.pol, self.stop = sps, pol, stop_bits
        self.buf = np.zeros(0)
        self.base = 0
        self.pos = 0            # absolute index of next sample to examine for a start edge
        self.score = 0.0
        self.figs = False

    def feed(self, d):
        out = []
        self.buf = np.concatenate((self.buf, d * self.pol))
        sps = self.sps
        need = int(7.0 * sps) + 2
        while True:
            i = self.pos - self.base
            if i + need >= len(self.buf):
                break
            if not (self.buf[i] >= 0 and self.buf[i + 1] < 0):      # mark -> space edge
                self.pos += 1
                continue
            s0 = i + 1

            def mean_at(bit):
                c = s0 + (bit + 0.5) * sps
                a, b = int(c - 0.3 * sps), int(c + 0.3 * sps) + 1
                return float(np.mean(self.buf[a:b]))
            if mean_at(0) >= 0:                                       # not a real start bit
                self.pos += 1
                continue
            bits = [mean_at(k) > 0 for k in range(1, 6)]
            ok = mean_at(6) > 0
            code = sum(b << k for k, b in enumerate(bits))
            self.score = 0.95 * self.score + (0.05 if ok else -0.05)
            out.append((code, ok))
            self.pos = self.base + s0 + int((6.0 + min(self.stop, 1.0) * 0.5) * sps)
        drop = max(0, self.pos - self.base - 2)
        self.buf = self.buf[drop:]
        self.base += drop
        return out


class RTTYDecoder(Decoder):
    name = "RTTY"

    def __init__(self, emit, fs=12000.0, baud=45.45, shift=170.0, center=0.0, polarity="auto",
                 usos=True, stop_bits=1.5):
        super().__init__(emit, fs)
        self.demod = FSKDemod(fs, baud, shift, center, emit)
        self.framers = {+1: _AsyncFramer(self.demod.sps, +1, stop_bits),
                        -1: _AsyncFramer(self.demod.sps, -1, stop_bits)}
        self.polarity = polarity
        self.usos = usos
        self.active = +1 if polarity in ("auto", "normal") else -1
        self.squelch = 0.0

    def feed(self, x, t_end):
        if not len(x):
            return
        d, level = self.demod.process(x)
        results = {p: f.feed(d) for p, f in self.framers.items()}
        if self.polarity == "auto":
            best = max(self.framers, key=lambda p: self.framers[p].score)
            if best != self.active and self.framers[best].score > self.framers[self.active].score + 0.15:
                self.active = best
                self.emit("status", f"RTTY polarity {'normal' if best > 0 else 'reversed'}")
        fr = self.framers[self.active]
        if fr.score < 0.4:          # squelch: stop bits not checking out -> noise
            return
        txt = []
        for code, ok in results[self.active]:
            if not ok:
                continue
            if code == LTRS:
                fr.figs = False
            elif code == FIGS:
                fr.figs = True
            else:
                ch = (ITA2_FIGS if fr.figs else ITA2_LTRS)[code]
                if ch == " " and self.usos:
                    fr.figs = False
                if ch == "\r" or ch in "\x00\x07":
                    continue
                txt.append(ch)
        if txt:
            self.emit("text", "".join(txt))


# --------------------------------------------------------------------------------- NAVTEX

NAVTEX_SUBJECTS = {
    "A": "navigational warning", "B": "meteorological warning", "C": "ice report",
    "D": "search & rescue / piracy", "E": "meteorological forecast", "F": "pilot service",
    "G": "AIS", "H": "LORAN", "J": "GNSS", "K": "other nav aid", "L": "nav warning (extra)",
    "T": "test", "V": "special service", "W": "special service", "X": "special service",
    "Y": "special service", "Z": "no messages on hand",
}


class NavtexDecoder(Decoder):
    name = "NAVTEX"

    def __init__(self, emit, fs=12000.0, center=0.0):
        super().__init__(emit, fs)
        self.demod = FSKDemod(fs, 100.0, 170.0, center, emit)
        self.sps = self.demod.sps
        self.phase, self.prev = 0.0, 0.0
        self.bits: list[int] = []
        self.nbits = 0
        self.align = np.zeros((7, 2))          # EMA of "word has weight 4" per (offset, polarity)
        self.cur = None                        # (offset, polarity) once locked
        self.words: list[int] = []
        self.wbase = 0
        self.next_out = 0
        self.dxpar = None                      # word parity of DX slots
        self.rev_score = 0.0                   # >0: bit order looks reversed
        self.figs = False
        self.msg = ""
        self.inmsg = False
        self.errs = 0

    def feed(self, x, t_end):
        if not len(x):
            return
        d, _ = self.demod.process(x)
        step = 1.0 / self.sps
        for v in d:                         # DPLL: transitions at integer phase, sample at .5
            if (v >= 0) != (self.prev >= 0):
                err = self.phase if self.phase < 0.5 else self.phase - 1.0
                self.phase -= 0.15 * err
            old = self.phase
            self.phase += step
            if old < 0.5 <= self.phase:
                self._bit(1 if v >= 0 else 0)
            if self.phase >= 1.0:
                self.phase -= 1.0
            self.prev = v

    def _bit(self, b):
        self.bits.append(b)
        self.nbits += 1
        if len(self.bits) > 7:
            self.bits = self.bits[-7:]
        if len(self.bits) < 7:
            return
        o = self.nbits % 7
        w = sum(self.bits)
        self.align[o, 0] = 0.9 * self.align[o, 0] + 0.1 * (w == 4)
        self.align[o, 1] = 0.9 * self.align[o, 1] + 0.1 * (w == 3)
        best = np.unravel_index(np.argmax(self.align), self.align.shape)
        if self.cur is None or (best != self.cur and self.align[best] > self.align[self.cur] + 0.25):
            if self.align[best] > 0.6:
                if self.cur is None:
                    self.emit("status", "NAVTEX character sync acquired")
                self.cur = (int(best[0]), int(best[1]))
        if self.cur is None or o != self.cur[0]:
            return
        bits = self.bits if self.cur[1] == 0 else [1 - x for x in self.bits]
        code = 0
        for x in bits:                         # first received bit = MSB
            code = (code << 1) | x
        if self.rev_score > 3:
            code = int(f"{code:07b}"[::-1], 2)
        self._word(code)

    def _word(self, code):
        rcode = int(f"{code:07b}"[::-1], 2)
        if code in (C476_ALPHA, C476_REP):
            self.rev_score = max(-5.0, self.rev_score - 1)
        elif rcode in (C476_ALPHA, C476_REP):
            self.rev_score = min(10.0, self.rev_score + 1)
        self.words.append(code)
        n = self.wbase + len(self.words)            # index one past the newest word
        # which word parity carries DX (first copy)?  RX at p+5 repeats DX at p.
        lo = max(self.wbase, n - 46)
        cnt = [0, 0]
        for i in range(lo, n - 5):
            a, b = self.words[i - self.wbase], self.words[i + 5 - self.wbase]
            if a == b and a in CCIR476 or a == b and a in (C476_LTRS, C476_FIGS):
                cnt[i % 2] += 1
        if max(cnt) >= 3 and max(cnt) > 2 * min(cnt):
            self.dxpar = int(np.argmax(cnt))
        squelched = self.align[self.cur] < 0.6
        if self.dxpar is None:                      # nothing repeated yet: hold a short backlog
            self.next_out = max(self.next_out, n - 20)
            return
        # emit DX positions once their RX copy has arrived (output lags ~0.7 s)
        while self.next_out + 5 < n:
            p = self.next_out
            self.next_out += 1
            if p < self.wbase or p % 2 != self.dxpar or squelched:
                continue
            self._dxrx(self.words[p - self.wbase], self.words[p + 5 - self.wbase])
        if len(self.words) > 80:
            cut = len(self.words) - 60
            self.words = self.words[cut:]
            self.wbase += cut

    def _dxrx(self, dx, rx):
        if dx in _VALID476:
            c = dx
        elif rx in _VALID476:
            c = rx
        else:
            self.errs += 1
            if self.errs <= 2:
                self._char("*")
            return
        self.errs = 0
        if c == C476_LTRS:
            self.figs = False
        elif c == C476_FIGS:
            self.figs = True
        elif c in CCIR476:
            ch = CCIR476[c][1 if self.figs else 0]
            if ch not in ("\r", "\x07"):
                self._char(ch)

    def _char(self, ch):
        self.emit("text", ch)
        self.msg = (self.msg + ch)[-4000:]
        tail = self.msg[-12:]
        if not self.inmsg and "ZCZC" in tail:
            self.inmsg = True
            self.msg = "ZCZC"
        elif self.inmsg and self.msg.endswith("NNNN"):
            self.inmsg = False
            self._message(self.msg)
            self.msg = ""
        elif self.inmsg and len(self.msg) == 9:
            hdr = self.msg[5:9]
            if len(hdr) == 4:
                subj = NAVTEX_SUBJECTS.get(hdr[1], "?")
                self.emit("status", f"NAVTEX message: station {hdr[0]}, {subj}, no. {hdr[2:]}")

    def _message(self, text):
        hdr = text[5:9] if len(text) >= 9 else "????"
        self.emit("message", dict(station=hdr[0], subject=NAVTEX_SUBJECTS.get(hdr[1:2], "?"),
                                  number=hdr[2:], text=text))
