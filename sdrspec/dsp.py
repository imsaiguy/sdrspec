"""DSP building blocks: streaming resampler, NCO mixer, demodulator, spectrogram.

All classes are stateful so they can be fed arbitrary-sized blocks of a
continuous stream without edge artifacts.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import fft as sfft
from scipy import signal

MODES = ("AM", "USB", "LSB", "CW", "NFM", "WFM")

# Wideband FM (broadcast): +-75 kHz deviation, 15 kHz audio.  75 us de-emphasis is the North
# America / Japan standard; use 50e-6 for Europe, Australia and most of the rest of the world.
WFM_DEEMPHASIS = 75e-6
WFM_DEVIATION = 75e3
WFM_FS = 240000.0          # intermediate rate: wide enough for a ~200 kHz channel


class StreamResampler:
    """Rational-ratio polyphase FIR resampler for real or complex streams."""

    def __init__(self, fs_in: float, fs_out: float, quality: int = 10, max_den: int = 4000):
        ratio = Fraction(int(round(fs_out)), int(round(fs_in))).limit_denominator(max_den)
        self.L, self.M = ratio.numerator, ratio.denominator
        self.fs_in = float(fs_in)
        self.fs_out = self.fs_in * self.L / self.M
        self.passthrough = self.L == self.M
        if self.passthrough:
            return
        r = max(self.L, self.M)
        self.P = max(16, math.ceil(quality * r / self.L))          # taps per phase
        h = signal.firwin(self.P * self.L, 0.9 / r, window=("kaiser", 8.0)) * self.L
        H = h.reshape(self.P, self.L).T                             # H[p, j] = h[j*L + p]
        self.Hr = np.ascontiguousarray(H[:, ::-1]).astype(np.float32)
        self.buf = None
        self.buf_start = -(self.P - 1)
        self.n_next = 0

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.passthrough:
            return x
        if self.buf is None:
            dt = np.complex64 if np.iscomplexobj(x) else np.float32
            self.buf = np.zeros(self.P - 1, dt)
        buf = np.concatenate((self.buf, x.astype(self.buf.dtype, copy=False)))
        end = self.buf_start + len(buf)                      # global index (exclusive)
        n_end = (end * self.L + self.M - 1) // self.M        # outputs computable
        if n_end > self.n_next:
            u = np.arange(self.n_next, n_end, dtype=np.int64) * self.M
            i_loc = u // self.L - self.buf_start - (self.P - 1)
            win = sliding_window_view(buf, self.P)[i_loc]
            y = np.einsum("ij,ij->i", self.Hr[u % self.L], win).astype(buf.dtype)
        else:
            y = np.zeros(0, buf.dtype)
        self.n_next = max(self.n_next, n_end)
        keep = (self.n_next * self.M) // self.L - self.buf_start - (self.P - 1)
        keep = max(0, min(keep, len(buf)))
        self.buf = buf[keep:]
        self.buf_start += keep
        return y


class Mixer:
    """Phase-continuous complex frequency shifter: out = x * exp(-j*2*pi*f*t)."""

    def __init__(self, fs: float):
        self.fs = float(fs)
        self.phase = 0.0

    def process(self, x: np.ndarray, freq: float) -> np.ndarray:
        if freq == 0.0:
            return x.astype(np.complex64, copy=False)
        w = -2.0 * math.pi * freq / self.fs
        ph = self.phase + w * np.arange(len(x))
        self.phase = (self.phase + w * len(x)) % (2.0 * math.pi)
        return (x * np.exp(1j * ph)).astype(np.complex64)


class Demodulator:
    """I/Q -> audio.  Tune by `offset` (Hz from the I/Q centre frequency).

    Modes: AM, USB, LSB, CW (carrier at `offset` comes out as a `cw_pitch` tone),
    NFM and WFM (broadcast FM, mono).  `process` returns (raw_audio, agc_audio);
    decoders should use the raw audio because AGC distorts amplitude-keyed time codes.

    WFM needs a ~200 kHz channel, far wider than the 48 kHz audio rate the other modes
    filter at, so it has its own path: mix -> 240 kS/s -> channel filter -> FM
    discriminator -> de-emphasis -> 48 kS/s -> 15 kHz low-pass.
    """

    def __init__(self, fs_in: float, fs_audio: float = 48000.0):
        self.fs_in = float(fs_in)
        self._fs_audio_req = float(fs_audio)
        self.mixer = Mixer(fs_in)
        self.resampler = StreamResampler(fs_in, fs_audio)
        self.fs_audio = self.resampler.fs_out
        self.mode, self.bw, self.offset, self.cw_pitch, self.agc = "AM", 6000.0, 0.0, 700.0, True
        self._dc_zi = np.zeros(1)
        self._fm_prev = np.complex64(1.0)
        self._agc_level = 1e-4
        self._gain = 1.0
        self.rf_power = 0.0
        self._wfm_pre = None
        self._design()

    def configure(self, mode=None, bw=None, offset=None, cw_pitch=None, agc=None):
        redesign = False
        if mode is not None and mode != self.mode:
            if "WFM" in (mode, self.mode):          # the two paths use different resamplers: start clean
                self.resampler = StreamResampler(self.fs_in, self._fs_audio_req)
                self.fs_audio = self.resampler.fs_out
                self._wfm_pre = None
            self.mode, redesign = mode, True
        if bw is not None and float(bw) != self.bw:
            self.bw, redesign = float(bw), True
        if cw_pitch is not None and float(cw_pitch) != self.cw_pitch:
            self.cw_pitch, redesign = float(cw_pitch), True
        if offset is not None:
            self.offset = float(offset)
        if agc is not None:
            self.agc = bool(agc)
        if redesign:
            self._design()

    def passband(self) -> tuple[float, float]:
        """Audio-domain passband (Hz relative to the mixed-down signal)."""
        bw = max(self.bw, 50.0)
        if self.mode == "USB":
            return 100.0, max(bw, 300.0)
        if self.mode == "LSB":
            return -max(bw, 300.0), -100.0
        if self.mode == "CW":
            return self.cw_pitch - bw / 2, self.cw_pitch + bw / 2
        return -bw / 2, bw / 2

    def _design_wfm(self):
        if self._wfm_pre is None:
            self._wfm_pre = StreamResampler(self.fs_in, min(self.fs_in, WFM_FS))
            self._wfm_post = StreamResampler(self._wfm_pre.fs_out, self._fs_audio_req)
            self.fs_audio = self._wfm_post.fs_out
        fs = self._wfm_pre.fs_out
        half = min(max(self.bw, 20000.0) / 2, 0.42 * fs)
        self._wfm_h = signal.firwin(129, half, fs=fs, window=("kaiser", 6.0)).astype(np.complex64)
        self._wfm_zi = np.zeros(len(self._wfm_h) - 1, np.complex64)
        alpha = 1.0 - math.exp(-1.0 / (fs * WFM_DEEMPHASIS))
        self._wfm_de = (np.array([alpha]), np.array([1.0, -(1.0 - alpha)]))
        self._wfm_de_zi = np.zeros(1)
        self._wfm_lp = signal.firwin(129, 15000.0, fs=self.fs_audio, window=("kaiser", 7.0))
        self._wfm_lp_zi = np.zeros(len(self._wfm_lp) - 1)
        self._wfm_scale = fs / (2.0 * math.pi * WFM_DEVIATION)
        self._wfm_prev = np.complex64(1.0)

    def _process_wfm(self, iq: np.ndarray):
        x = self._wfm_pre.process(self.mixer.process(iq, self.offset))
        if len(x) == 0:
            e = np.zeros(0, np.float32)
            return e, e
        y, self._wfm_zi = signal.lfilter(self._wfm_h, 1.0, x, zi=self._wfm_zi)
        self.rf_power = float(np.mean(y.real ** 2 + y.imag ** 2))
        z = np.concatenate(([self._wfm_prev], y))
        self._wfm_prev = y[-1]
        a = np.angle(z[1:] * np.conj(z[:-1])) * self._wfm_scale        # +-75 kHz deviation -> +-1
        a, self._wfm_de_zi = signal.lfilter(*self._wfm_de, a, zi=self._wfm_de_zi)
        a = self._wfm_post.process(a.astype(np.float32))
        if len(a) == 0:
            e = np.zeros(0, np.float32)
            return e, e
        a, self._wfm_lp_zi = signal.lfilter(self._wfm_lp, 1.0, a, zi=self._wfm_lp_zi)   # also removes the 19 kHz pilot
        raw = a.astype(np.float32)
        return raw, (self._apply_agc(raw) if self.agc else np.clip(raw, -1, 1))

    def _design(self):
        if self.mode == "WFM":
            self._design_wfm()
            return
        fs = self.fs_audio
        lo, hi = self.passband()
        fc, half = (lo + hi) / 2, min((hi - lo) / 2, 0.45 * fs)
        n = 257
        h = signal.firwin(n, half, fs=fs, window=("kaiser", 7.0))
        k = np.arange(n) - (n - 1) / 2
        self.h = (h * np.exp(2j * np.pi * fc * k / fs)).astype(np.complex64)
        self.zi = np.zeros(n - 1, np.complex64)

    def process(self, iq: np.ndarray):
        if self.mode == "WFM":
            return self._process_wfm(iq)
        shift = self.offset - (self.cw_pitch if self.mode == "CW" else 0.0)
        x = self.resampler.process(self.mixer.process(iq, shift))
        if len(x) == 0:
            e = np.zeros(0, np.float32)
            return e, e
        y, self.zi = signal.lfilter(self.h, 1.0, x, zi=self.zi)
        self.rf_power = float(np.mean(y.real ** 2 + y.imag ** 2))     # RF power inside the passband
        if self.mode == "AM":
            a, self._dc_zi = signal.lfilter([1.0, -1.0], [1.0, -0.9995], np.abs(y), zi=self._dc_zi)
        elif self.mode == "NFM":
            z = np.concatenate(([self._fm_prev], y))
            a = np.angle(z[1:] * np.conj(z[:-1])) / np.pi
            self._fm_prev = y[-1]
        else:
            a = y.real
        raw = a.astype(np.float32)
        return raw, (self._apply_agc(raw) if self.agc else np.clip(raw, -1, 1))

    def _apply_agc(self, a: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(a))) + 1e-12
        decay = math.exp(-len(a) / (self.fs_audio * 0.8))
        self._agc_level = max(peak, self._agc_level * decay)
        g_new = 0.3 / self._agc_level
        g = np.linspace(self._gain, g_new, len(a), dtype=np.float32)
        self._gain = g_new
        return np.clip(a * g, -1.0, 1.0)


class Spectrogram:
    """Streaming power spectrum rows (dB) for a waterfall display.

    Each row is the mean power of all FFTs in 1/rows_per_sec seconds (FFTs
    overlap when a row is shorter than one FFT).  Slow rows (e.g. one per
    minute for a 24-hour waterfall) are accumulated FFT by FFT, so memory stays
    small however long the row interval is.
    Complex input gives a two-sided (fftshifted) row, real input one-sided.
    """

    def __init__(self, fs: float, nfft: int, is_complex: bool, rows_per_sec: float = 15.0):
        self.fs, self.nfft, self.is_complex = float(fs), int(nfft), is_complex
        self.win = signal.windows.blackmanharris(self.nfft).astype(np.float32)
        self.norm = 1.0 / float(np.sum(self.win)) ** 2
        self.hop = max(1, int(round(fs / rows_per_sec)))
        self.buf = np.zeros(0, np.complex64 if is_complex else np.float32)
        self.acc, self.acc_n, self.acc_len = None, 0, 0
        if is_complex:
            self.freqs = np.fft.fftshift(np.fft.fftfreq(self.nfft, 1.0 / fs))
        else:
            self.freqs = np.fft.rfftfreq(self.nfft, 1.0 / fs)

    @property
    def df(self) -> float:
        return self.fs / self.nfft

    def _spectra(self, segs):
        """|FFT|^2 of each row of segs, single precision, several FFTs in parallel on all cores."""
        w = segs * self.win
        f = sfft.fft(w, axis=1, workers=-1) if self.is_complex else sfft.rfft(w, axis=1, workers=-1)
        p = f.real ** 2 + f.imag ** 2
        return np.fft.fftshift(p, axes=1) if self.is_complex else 2.0 * p

    def _power(self, segs):
        return np.sum(self._spectra(segs), axis=0, dtype=np.float64)

    def _row(self, p, n):
        return (10.0 * np.log10(p / n * self.norm + 1e-20)).astype(np.float32)

    def process(self, x: np.ndarray) -> list[np.ndarray]:
        self.buf = np.concatenate((self.buf, x.astype(self.buf.dtype, copy=False)))
        rows = []
        if self.hop < self.nfft:
            # fast rows: one FFT per row, overlapping; all rows ready in this block go in one batch
            k = (len(self.buf) - self.nfft) // self.hop + 1 if len(self.buf) >= self.nfft else 0
            if k:
                segs = sliding_window_view(self.buf, self.nfft)[::self.hop][:k]
                for p in self._spectra(segs):
                    rows.append(self._row(p, 1))
                self.buf = self.buf[k * self.hop:]
            return rows
        # slow rows: accumulate consecutive FFTs until the row interval is full
        while True:
            need = self.hop - self.acc_len            # samples still missing from this row
            k = min(len(self.buf) // self.nfft, need // self.nfft)
            if k:
                p = self._power(self.buf[:k * self.nfft].reshape(k, self.nfft))
                self.acc = p if self.acc is None else self.acc + p
                self.acc_n += k
                self.acc_len += k * self.nfft
                self.buf = self.buf[k * self.nfft:]
            need = self.hop - self.acc_len
            if need < self.nfft and self.acc_n:
                skip = max(0, min(need, len(self.buf)))   # leftover < 1 FFT: skip it to keep timing
                if skip < need:
                    break
                self.buf = self.buf[skip:]
                rows.append(self._row(self.acc, self.acc_n))
                self.acc, self.acc_n, self.acc_len = None, 0, 0
            elif not k:
                break
        return rows
