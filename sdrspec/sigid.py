"""Signal identification: guess what kind of signal is near the tuned frequency.

SignalAnalyzer is pure DSP (no threads, no GUI).  It is fed complex baseband that is centred on the tuned
frequency at 48 kS/s, measures the strongest signal within a search window (frequency, bandwidth, level,
keying, tones, symbol rate, PSK order, slot timing ...) and ranks what it could be with a rule based
classifier.  SignalID wraps it for the engine: mixes/decimates the I/Q on a worker thread and emits
("SigID", "sigid", result) events.

It is a best guess from measurements.  Nothing is decoded here; the confidence numbers are relative
scores, not probabilities.
"""
from __future__ import annotations

import collections
import math
import queue
import threading
import time

import numpy as np
from scipy import signal as sps
from scipy.ndimage import median_filter

from .dsp import Mixer, StreamResampler

FS = 48000.0                  # analysis sample rate (complex)
HIST_S = 16.0                 # seconds of baseband kept for the spectral analysis
LOG_S = 300.0                 # seconds of the keying / slot timing log
SLOT = 0.1                    # timing log resolution, s
MIN_S = 6.0                   # first result after this much signal
STD_BAUD = (6.25, 23.4, 31.25, 45.45, 50.0, 62.5, 75.0, 100.0, 110.0, 125.0, 150.0, 200.0, 300.0, 600.0,
            1200.0, 2400.0, 4800.0, 9600.0)

# frequencies (kHz) used as hints, never as proof
TIME_STATIONS = (2500.0, 5000.0, 10000.0, 15000.0, 20000.0, 25000.0, 60.0, 77.5, 40.0, 68.5, 66.67)
SW_BROADCAST = ((5900, 6200), (7200, 7450), (9400, 9900), (11600, 12100), (13570, 13870), (15100, 15800),
                (17480, 17900), (18900, 19020), (21450, 21850), (25670, 26100), (2300, 2495), (3200, 3400),
                (3900, 4000), (4750, 5060), (530, 1710))
NAVTEX_KHZ = (518.0, 490.0, 4209.5)
BUZZER_KHZ = 4625.0


def trap(x, a, b, c, d) -> float:
    """Membership: 0 below a, ramps up to 1 at b, 1 until c, ramps down to 0 at d."""
    if x is None or x != x:
        return 0.0
    if x <= a or x >= d:
        return 0.0
    if x < b:
        return (x - a) / max(b - a, 1e-12)
    if x <= c:
        return 1.0
    return (d - x) / max(d - c, 1e-12)


def _db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-30))


def snap_baud(b: float | None):
    if not b:
        return None, None
    best = min(STD_BAUD, key=lambda s: abs(s - b) / s)
    return (best if abs(best - b) / best < 0.05 else None), b


def _welch(x, fs, nfft, hop=None):
    hop = hop or nfft // 2
    nfr = (len(x) - nfft) // hop + 1
    if nfr < 1:
        return None, None
    w = np.hanning(nfft)
    acc = np.zeros(nfft)
    for i in range(nfr):
        acc += np.abs(np.fft.fft(x[i * hop:i * hop + nfft] * w)) ** 2
    acc /= nfr * fs * np.sum(w ** 2)
    return np.fft.fftshift(acc), np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / fs))


def _runs(mask):
    """(start, end) index pairs of the True runs of a boolean array (end exclusive)."""
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _line(series, fs_s, fmin, fmax, nmax=1 << 17, subharm=False):
    """Strongest spectral line of a series: (frequency, prominence in dB over the local floor).
    With subharm=True a line at f/2..f/6 that is also clearly there is taken as the fundamental."""
    x = np.asarray(series, np.float64)[:nmax]
    if len(x) < 64:
        return None
    x = x - x.mean()
    n = len(x)
    S = np.abs(np.fft.rfft(x * np.hanning(n)))
    f = np.fft.rfftfreq(n, 1.0 / fs_s)
    sel = (f >= fmin) & (f <= fmax)
    if sel.sum() < 12:
        return None
    Ss, fsel = S[sel], f[sel]
    med = median_filter(Ss, size=max(31, (len(Ss) // 25) | 1), mode="nearest")
    ratio = Ss / (med + 1e-30)
    j = int(np.argmax(ratio))
    if subharm:
        best = ratio[j]
        for k in (6, 5, 4, 3, 2):
            f0 = fsel[j] / k
            if f0 < max(fmin, 2.0):
                continue
            m = (fsel > f0 * 0.97) & (fsel < f0 * 1.03)
            if m.any() and ratio[m].max() >= max(5.0, 0.45 * best):
                j = int(np.flatnonzero(m)[int(np.argmax(ratio[m]))])
                break
    return float(fsel[j]), float(20 * np.log10(ratio[j] + 1e-30))


class SignalAnalyzer:
    def __init__(self, fs: float = FS, window_hz: float = 10000.0):
        self.fs = float(fs)
        self.window_hz = float(window_hz)
        self.wide = None                       # (freqs rel. to tune, psd) from the raw I/Q, set by the wrapper
        self.reset()

    # ------------------------------------------------------------------ input
    def reset(self):
        self.buf = np.zeros(0, np.complex64)
        self.log: collections.deque = collections.deque(maxlen=int(LOG_S / SLOT))   # (t, band power)
        self.tgt = None                        # (f_lo, f_hi) of the signal being logged
        self._pend = np.zeros(0, np.complex64)
        self._t_end = None
        self.n_total = 0

    def set_window(self, hz: float):
        self.window_hz = float(hz)

    def push(self, y: np.ndarray, t_end: float | None = None):
        """Append baseband (centred on the tuned frequency) ending at wall-clock time t_end."""
        if not len(y):
            return
        n_keep = int(HIST_S * self.fs)
        self.buf = np.concatenate((self.buf, y.astype(np.complex64, copy=False)))[-n_keep:]
        self.n_total += len(y)
        if t_end is not None:
            self._t_end = t_end
        if self.tgt is None or t_end is None:
            return
        # timing log: power of the target band in 100 ms slots
        self._pend = np.concatenate((self._pend, y.astype(np.complex64, copy=False)))
        ns = int(SLOT * self.fs)
        nf = 4096
        k = len(self._pend) // ns
        if k == 0:
            return
        f_lo, f_hi = self.tgt
        bins = np.fft.fftshift(np.fft.fftfreq(nf, 1.0 / self.fs))
        sel = (bins >= f_lo - 12) & (bins <= f_hi + 12)
        w = np.hanning(nf)
        for i in range(k):
            seg = self._pend[i * ns:i * ns + ns]
            seg = np.pad(seg, (0, max(0, nf - len(seg))))[:nf]
            p = np.abs(np.fft.fftshift(np.fft.fft(seg * w))) ** 2
            tt = t_end - (len(self._pend) - (i + 1) * ns) / self.fs
            self.log.append((tt, float(p[sel].sum())))
        self._pend = self._pend[k * ns:]

    # ------------------------------------------------------------------ analysis
    def analyze(self, tune_hz: float | None = None, dc_hz: float | None = None):
        """Measure and classify.  Returns a result dict, or None if there is not enough data yet."""
        fs = self.fs
        if len(self.buf) < MIN_S * fs:
            return None
        x = self.buf
        observed = self.n_total / fs
        psd, fr = _welch(x, fs, 16384)
        if psd is None:
            return None
        df = fr[1] - fr[0]
        usable = np.abs(fr) < 0.85 * fs / 2
        n0 = float(np.percentile(psd[usable], 20)) * 1.1
        F = dict(observed_s=observed, n0=n0, tune_hz=tune_hz, window_hz=self.window_hz)
        # wide-band view (FM broadcast and other wide signals) comes from the raw I/Q
        F["wide"] = self._wide_features(tune_hz)
        F["pulse"] = self._pulses(x)
        win = (np.abs(fr) <= self.window_hz) & usable
        regs = _regions(psd, df, n0)
        # ignore a lone DC / LO spike
        regs = [r for r in regs if not (dc_hz is not None and (r[1] - r[0]) * df < 15 and
                                        abs(fr[(r[0] + r[1]) // 2] - dc_hz) < 12)]
        regs = [r for r in regs if usable[(r[0] + r[1]) // 2]]
        in_win = [r for r in regs if win[r[0]:r[1] + 1].any()]
        F["n_signals"] = len(in_win)
        if not in_win:
            F["none"] = True                       # (the timing log keeps running: slot signals pause between bursts)
            F["peak_snr_db"] = float(_db(psd[win].max() / n0)) if win.any() else 0.0
            return self._finish(F, tune_hz)
        s, e, pw = max(in_win, key=lambda r: r[2])
        self._measure(F, x, psd, fr, df, n0, s, e, usable)
        # the timing log follows one target; it only moves to another signal that persists for 3 analyses
        f_lo, f_hi = F["f_lo"], F["f_hi"]
        ctr = (f_lo + f_hi) / 2
        if self.tgt is None:
            self._set_target(f_lo, f_hi)
        elif abs((self.tgt[0] + self.tgt[1]) / 2 - ctr) > max(120.0, 0.6 * (f_hi - f_lo)):
            self._pending_n = getattr(self, "_pending_n", 0) + 1
            if self._pending_n >= 3:
                self._set_target(f_lo, f_hi)
        else:
            self._pending_n = 0
        F["slot"] = self._slots()
        return self._finish(F, tune_hz)

    def _set_target(self, f_lo, f_hi):
        self.tgt = (f_lo, f_hi)
        self._pending_n = 0
        self.log.clear()
        self._pend = np.zeros(0, np.complex64)

    def _pulses(self, x):
        """Short wide-band pulses repeating at a fixed rate (radar, chirp sounders): 1 ms power series."""
        k = int(0.001 * self.fs)
        n = len(x) // k
        if n < 2000:
            return None
        pk = (x[:n * k].real.astype(np.float64) ** 2 + x[:n * k].imag.astype(np.float64) ** 2).reshape(n, k).mean(1)
        med = float(np.median(pk))
        crest = float(pk.max() / (med + 1e-30))
        duty = float((pk > 0.3 * pk.max()).mean())
        line = _line(pk, 1000.0, 0.5, 250.0)
        hi = pk > max(4 * med, 0.3 * pk.max())
        return dict(crest=crest, duty=duty, line=line, active=float(hi.mean()))

    def _wide_features(self, tune_hz):
        w = self.wide
        if w is None:
            return None
        fr, psd = w
        df = fr[1] - fr[0]
        n0 = float(np.percentile(psd, 20)) * 1.1
        near = np.abs(fr) < 140e3
        if not near.any():
            return None
        sig = np.maximum(psd - 1.15 * n0, 0)
        tot = sig[near].sum()
        if tot <= 0:
            return None
        c = np.cumsum(np.where(near, sig, 0))
        lo, hi = np.searchsorted(c, 0.005 * c[-1]), np.searchsorted(c, 0.995 * c[-1])
        out = dict(obw=(hi - lo + 1) * df, f_ctr=float(fr[(lo + hi) // 2]),
                   snr_db=float(_db(tot * df / (n0 * df * near.sum()) if n0 > 0 else 0)),
                   peak_db=float(_db(psd[near].max() / n0)))
        # HD Radio hybrid: flat digital sidebands about 130-200 kHz either side of the station
        c0 = out["f_ctr"]
        up = (fr > c0 + 135e3) & (fr < c0 + 195e3)
        dn = (fr < c0 - 135e3) & (fr > c0 - 195e3)
        if up.sum() > 5 and dn.sum() > 5:
            out["hd_up_db"] = float(_db(np.mean(psd[up]) / n0))
            out["hd_dn_db"] = float(_db(np.mean(psd[dn]) / n0))
            out["hd_flat_up"] = float(np.std(_db(psd[up])))
            out["hd_flat_dn"] = float(np.std(_db(psd[dn])))
            cen = np.abs(fr - c0) < 60e3
            out["fm_peak_db"] = float(_db(np.mean(psd[cen]) / n0))
        return out

    # ------------------------------------------------------------------ measurements
    def _measure(self, F, x, psd, fr, df, n0, s, e, usable):
        fs = self.fs
        m = int(max(60.0 / df, 0.5 * (e - s)))
        a, b = max(s - m, 0), min(e + m + 1, len(psd))
        sm = np.convolve(psd[a:b], np.ones(3) / 3, "same")
        sig = np.maximum(sm - 1.15 * n0, 0)
        tot = float(sig.sum())
        c = np.cumsum(sig)
        lo = int(np.searchsorted(c, 0.005 * tot))
        hi = int(np.searchsorted(c, 0.995 * tot))
        i_lo, i_hi = a + lo, min(a + hi, len(psd) - 1)
        f_lo, f_hi = float(fr[i_lo]), float(fr[i_hi])
        obw = (i_hi - i_lo + 1) * df
        P = float(np.sum(np.maximum(psd[i_lo:i_hi + 1] - n0, 0)) * df)
        F.update(f_lo=f_lo, f_hi=f_hi, obw=obw, f_ctr=(f_lo + f_hi) / 2, p_sig=P,
                 snr2500=float(_db(P / (n0 * 2500.0))), snr_obw=float(_db(P / (n0 * max(obw, df)))))
        reg = psd[i_lo:i_hi + 1]
        ipk = i_lo + int(np.argmax(np.convolve(reg, np.ones(3) / 3, "same")))
        F["f_peak"] = float(fr[ipk])
        near = slice(max(i_lo, ipk - 3), min(i_hi, ipk + 3) + 1)
        F["carrier_ratio"] = float(np.sum(np.maximum(psd[near] - n0, 0)) * df / max(P, 1e-30))
        up = np.sum(np.maximum(psd[ipk + 4:i_hi + 1] - n0, 0))
        dn = np.sum(np.maximum(psd[i_lo:max(i_lo, ipk - 3)] - n0, 0))
        F["sideband_db"] = float(_db((up + 1e-30) / (dn + 1e-30)))      # + = more power above the strongest line
        # flatness of the occupied band (OFDM / PSK modems are flat topped)
        core = reg[int(0.15 * len(reg)):int(0.85 * len(reg)) + 1]
        F["flat_db"] = float(np.std(_db(np.convolve(core, np.ones(5) / 5, "valid")))) if len(core) > 8 else 0.0

        # ---- narrow-band baseband of the target
        bw_ext = max(1.3 * obw + 60.0, 100.0)
        D = int(max(1, min(fs / (4.0 * bw_ext), 400)))
        n = np.arange(len(x))
        xs = x * np.exp(-2j * math.pi * F["f_ctr"] / fs * n).astype(np.complex64)
        y = sps.resample_poly(xs, 1, D) if D > 1 else xs
        y = y[int(0.05 * len(y)):]                                         # filter start-up
        fs_y = fs / D
        F["fs_y"] = fs_y
        self._y_features(F, y, fs_y, n0)

    def _y_features(self, F, y, fs_y, n0):
        obw = F["obw"]
        Ny = n0 * fs_y
        p = (y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2)
        k = max(1, int(0.004 * fs_y))
        ps = np.convolve(p, np.ones(k) / k, "same")
        p90 = float(np.percentile(ps, 90))
        thr = max(Ny * 2.5, math.sqrt(Ny * p90)) if p90 > Ny * 3 else Ny * 2.5
        active = ps > thr
        F["duty"] = float(active.mean())
        act_ok = active.sum() > 0.02 * len(y) and p90 > Ny * 2.0
        # ---- fine spectrum (tones, narrow bandwidth)
        df_f = 0.5 if obw < 200 else (2.0 if obw < 2500 else 8.0)
        nper = int(max(64, min(len(y) // 2, fs_y / df_f)))
        psd_f, fr_f = _welch(y, fs_y, nper)
        F["tones"], F["obw_fine"] = [], obw
        if psd_f is not None:
            dff = fr_f[1] - fr_f[0]
            smf = np.convolve(psd_f, np.ones(5) / 5, "same")
            regs = _regions(smf, dff, n0, 4.0, max(30.0, 0.1 * obw))
            if regs:
                a, b, _ = max(regs, key=lambda r: r[2])
                mg = max(2, int(0.1 * (b - a)))
                a, b = max(0, a - mg), min(len(psd_f) - 1, b + mg)
                sigf = np.maximum(smf[a:b + 1] - 1.15 * n0, 0)
                if sigf.sum() > 0:
                    c = np.cumsum(sigf)
                    lo, hi = a + np.searchsorted(c, 0.005 * c[-1]), a + np.searchsorted(c, 0.995 * c[-1])
                    F["obw_fine"] = float((hi - lo + 1) * dff)
                    F["f_lo_fine"], F["f_hi_fine"] = float(fr_f[lo]), float(fr_f[min(hi, len(fr_f) - 1)])
            if obw < 3500:
                F["tones"] = self._tones(psd_f, fr_f, n0)
            F["comb"] = self._comb(psd_f, fr_f, n0, F.get("f_lo_fine"), F.get("f_hi_fine")) if obw > 600 else None
        F["psd_f"] = (fr_f, psd_f)
        # ---- keying / on-off
        F["cw"] = self._keying(ps, active, fs_y, F) if act_ok else None
        # ---- envelope and instantaneous frequency of the active part
        if act_ok:
            pa = p[active]
            s_lin = max(pa.mean() - Ny, 0.0) / Ny
            K = float(pa.var() / (pa.mean() ** 2 + 1e-30))
            Kc = (1 + 2 * s_lin) / (1 + s_lin) ** 2
            F["env_mod"] = K - Kc
            kk = max(1, int(0.04 * fs_y))
            nfr = len(p) // kk
            if nfr > 8:
                pf = p[:nfr * kk].reshape(nfr, kk).mean(1)
                af = pf > 2.0 * Ny                           # frames clearly above the noise
                F["pow_var"] = float(np.std(_db(pf[af]))) if af.sum() > 8 else 0.0
            else:
                F["pow_var"] = 0.0
        else:
            F["env_mod"], F["pow_var"] = 0.0, 0.0
        ph = np.angle(y[1:] * np.conj(y[:-1]))
        f_inst = ph * fs_y / (2 * math.pi)
        strong = ps[1:] > max(thr, 0.25 * p90)
        fi = sps.medfilt(f_inst, 5) if len(f_inst) > 5 else f_inst
        F["f_std"] = float(np.std(fi[strong])) if strong.sum() > 100 else 0.0
        self._levels(F, fi, strong, obw)
        # ---- symbol rate and PSK order
        F["baud"] = self._baud(y, fs_y, F) if act_ok else None
        rb = self._run_baud(fi, strong, F.get("levels", []), fs_y) if act_ok else None
        if rb and F.get("level_frac", 0) > 0.5:
            lb = F["baud"]
            if lb:
                # the spectral line is exact but may be a harmonic: take the line (or line/k) nearest the
                # autocorrelation estimate
                cands = [lb["rate"] / k for k in range(1, 7) if lb["rate"] / k > 3.0]
                best = min(cands, key=lambda c: abs(math.log(c / rb["rate"]))) if cands else None
                if best and abs(math.log(best / rb["rate"])) < 0.22:
                    sn, raw = snap_baud(best)
                    F["baud"] = dict(rate=raw, std=sn, prom_db=lb["prom_db"], source="tone transitions")
                else:
                    F["baud"] = rb
            else:
                F["baud"] = rb                              # FSK without a clear line: the autocorrelation width
        F["psk"] = self._psk(y, active) if act_ok else None
        F["period"] = self._period(ps, active, fs_y, fi, F)

    def _tones(self, psd_f, fr_f, n0):
        sm = np.convolve(psd_f, np.ones(3) / 3, "same")
        flo = median_filter(sm, size=max(15, len(sm) // 12 | 1), mode="nearest")
        ratio = sm / (flo + 1e-30)
        top = sm.max()
        pk, _ = sps.find_peaks(sm, height=max(top * 10 ** -1.3, 1.6 * n0), prominence=0.25 * np.maximum(flo, n0))
        return [(float(fr_f[i]), float(_db(sm[i] / top))) for i in pk][:40]

    def _comb(self, psd_f, fr_f, n0, f_lo, f_hi):
        """Regular line spacing of the spectrum (multi-tone modems): (spacing Hz, strength 0..1, lines)."""
        if f_lo is None:
            return None
        sel = (fr_f >= f_lo) & (fr_f <= f_hi)
        v = np.maximum(psd_f[sel] - n0, 0)
        if len(v) < 40:
            return None
        df = fr_f[1] - fr_f[0]
        v = v / (v.mean() + 1e-30) - 1.0
        v = v - np.convolve(v, np.ones(int(max(3, 300 / df))) / int(max(3, 300 / df)), "same")   # remove the slow trend
        ac = np.correlate(v, v, "full")[len(v) - 1:]
        ac = ac / (ac[0] + 1e-30)
        lo, hi = int(40 / df), min(int(600 / df), len(ac) - 2)
        if hi <= lo + 2:
            return None
        seg = ac[lo:hi]
        pk, _ = sps.find_peaks(seg, height=0.12)
        if not len(pk):
            return None
        j = pk[int(np.argmax(seg[pk]))]
        lag = (lo + j) * df
        return dict(spacing=float(lag), strength=float(seg[j]), lines=int((f_hi - f_lo) / lag))

    def _levels(self, F, fi, strong, obw):
        F["levels"], F["level_frac"] = [], 0.0
        v = fi[strong]
        if len(v) < 200:
            return
        half = 0.75 * obw + 40
        bins = 90
        h, edges = np.histogram(v, bins=bins, range=(-half, half))
        hs = np.convolve(h.astype(float), np.ones(3) / 3, "same")
        pk, _ = sps.find_peaks(hs, height=0.12 * hs.max(), prominence=0.08 * hs.max(), distance=2)
        ctr = 0.5 * (edges[1:] + edges[:-1])
        F["levels"] = [float(ctr[i]) for i in pk]
        F["level_w"] = [float(hs[i] / hs.sum()) for i in pk]
        if len(pk):
            w = (edges[1] - edges[0]) * 2.0
            inl = np.zeros(len(v), bool)
            for i in pk:
                inl |= np.abs(v - ctr[i]) < w
            F["level_frac"] = float(inl.mean())

    def _keying(self, ps, active, fs_y, F):
        """On/off keying elements from the smoothed power (CW)."""
        lp = _db(ps)
        lo, hi = float(np.percentile(lp, 10)), float(np.percentile(lp, 90))
        if hi - lo < 8.0:
            return None
        on = lp > 0.5 * (lo + hi)
        on = sps.medfilt(on.astype(np.uint8), 3).astype(bool)
        st, en = _runs(on)
        if len(st) < 5:
            return None
        inside = (st > 0) & (en < len(on))                 # whole elements only
        st, en = st[inside], en[inside]
        dur = (en - st) / fs_y
        dur = dur[dur > 0.008]
        if len(dur) < 6:
            return None
        gaps = (st[1:] - en[:-1]) / fs_y
        dot, dash = float(np.percentile(dur, 20)), float(np.percentile(dur, 85))
        ratio = dash / max(dot, 1e-9)
        return dict(n=len(dur), dot_s=dot, dash_s=dash, ratio=ratio, wpm=1.2 / max(dot, 1e-3),
                    gap_min=float(np.percentile(gaps, 15)) if len(gaps) else None)

    def _baud(self, y, fs_y, F):
        n = min(len(y), int(8 * fs_y)) if fs_y < 4000 else min(len(y), 1 << 17)
        y = y[-n:]
        ph = np.angle(y[1:] * np.conj(y[:-1]))
        dd = np.abs(np.angle(np.exp(1j * np.diff(ph))))
        env = (y.real.astype(np.float64) ** 2 + y.imag.astype(np.float64) ** 2)
        fmax = min(fs_y / 3.0, 5000.0)
        best = None
        for name, ser in (("phase steps", dd), ("envelope", env)):
            r = _line(ser, fs_y, 1.0, fmax, subharm=True)
            if r and (best is None or r[1] > best[2]):
                best = (r[0], name, r[1])
        if best is None or best[2] < 13.0:
            return None
        sn, raw = snap_baud(best[0])
        return dict(rate=raw, std=sn, prom_db=best[2], source=best[1])

    def _run_baud(self, fi, strong, levels, fs_y):
        """FSK symbol rate.  For random symbols the autocorrelation of the instantaneous frequency is a
        triangle one symbol time wide, so the symbol time is twice the lag where it has fallen to 0.5."""
        if len(levels) < 2:
            return None
        n = min(len(fi), 1 << 17)
        x = np.where(strong[-n:], fi[-n:], 0.0)
        x = x - x[strong[-n:]].mean() if strong[-n:].any() else x
        x = np.where(strong[-n:], x, 0.0)
        m = len(x)
        X = np.fft.rfft(x, 2 * m)
        r = np.fft.irfft(np.abs(X) ** 2)[:m]
        # normalise against the extrapolated lag-0 value (white noise only affects lag 0 itself)
        ref = r[1] + (r[1] - r[2])
        if ref <= 0:
            return None
        r = r / ref
        lag = np.flatnonzero(r[:int(0.2 * fs_y) + 3] < 0.5)
        if not len(lag) or lag[0] < 2:
            return None
        i = lag[0]
        tau = (i - 1) + (r[i - 1] - 0.5) / max(r[i - 1] - r[i], 1e-9)
        T = 2.0 * tau / fs_y
        rate = 1.0 / T
        sn, raw = snap_baud(rate)
        return dict(rate=raw, std=sn, prom_db=20.0, source="frequency autocorrelation")

    def _psk(self, y, active):
        n = min(len(y), 1 << 17)
        y, act = y[-n:], active[-n:]
        yu = y[act] / (np.abs(y[act]) + 1e-12)
        if len(yu) < 500:
            return None
        out = {}
        for k in (2, 4, 8):
            Z = np.abs(np.fft.fft(yu ** k, n=min(1 << 17, 1 << int(np.ceil(np.log2(len(yu)))))))
            out[k] = float(20 * np.log10(Z.max() / (np.median(Z) + 1e-30)))
        return out

    def _period(self, ps, active, fs_y, fi, F):
        """Periodic structure at low rates (fax lines, pulses, buzzers): frequency series and power series."""
        res = {}
        step = max(1, int(fs_y / 400.0))
        pw = ps[:len(ps) // step * step].reshape(-1, step).mean(1)
        r = _line(pw, fs_y / step, 0.2, 150.0)
        res["power"] = r
        res["slow"] = _line(pw, fs_y / step, 0.1, 2.0)           # buzzers and slow keying
        fz = fi[:len(fi) // step * step].reshape(-1, step).mean(1)
        r2 = _line(fz, fs_y / step, 0.4, 12.0)
        res["freq"] = r2
        # strength of the pulses: crest factor of the 1 ms power
        k = max(1, int(0.001 * fs_y))
        if len(ps) > 100 * k:
            pk = ps[:len(ps) // k * k].reshape(-1, k).mean(1)
            res["crest"] = float(pk.max() / (np.median(pk) + 1e-30))
            res["pk_duty"] = float((pk > 0.3 * pk.max()).mean())
        return res

    # ------------------------------------------------------------------ timing slots
    def _slots(self):
        if len(self.log) < 150:
            return None
        arr = np.array(self.log)
        t, p = arr[:, 0], _db(arr[:, 1])
        on = None
        for k, need in ((3, 5.0), (11, 3.5), (31, 2.2)):     # 0.3 s, 1 s, 3 s smoothing: weak signals need a longer one
            ps_ = np.convolve(p, np.ones(k) / k, "same")
            lo, hi = np.percentile(ps_, 4), np.percentile(ps_, 96)
            if hi - lo >= need:
                cand = sps.medfilt((ps_ > 0.5 * (lo + hi)).astype(np.uint8), 11).astype(bool)
                s0, e0 = _runs(cand)
                whole = (s0 > 0) & (e0 < len(cand))
                if whole.any() and ((e0 - s0)[whole] * SLOT >= 1.5).any():
                    on = cand
                    break
        if on is None:
            return dict(keyed=False, span_s=float(t[-1] - t[0]))
        st, en = _runs(on)
        inside = (st > 0) & (en < len(on))
        st, en = st[inside], en[inside]
        out = dict(keyed=True, span_s=float(t[-1] - t[0]), n_on=len(st))
        if not len(st):
            return out
        on_len = t[np.minimum(en, len(t) - 1)] - t[st]
        keep = on_len >= 0.5 * np.median(on_len)           # drop flicker runs
        st, on_len = st[keep], on_len[keep]
        starts = t[st]
        out["n_on"] = len(st)
        out["on_med"] = float(np.median(on_len))
        out["duty_log"] = float(on.mean())
        if len(starts) >= 2:
            out["period"] = float(np.median(np.diff(starts)))
        for per in (7.5, 15.0, 60.0, 120.0):
            ph = (starts % per) / per * 2 * math.pi
            mean_ph = math.atan2(np.mean(np.sin(ph)), np.mean(np.cos(ph)))
            err = (np.angle(np.exp(1j * (ph - mean_ph)))) * per / (2 * math.pi)       # seconds from the mean phase
            inl = np.abs(err) <= 1.2
            out[f"align{per:g}"] = dict(
                std_s=float(np.std(err[inl])) if inl.any() else 99.0, frac=float(inl.mean()),
                phase_s=float((mean_ph % (2 * math.pi)) / (2 * math.pi) * per))
        return out

    # ------------------------------------------------------------------ result
    def _finish(self, F, tune_hz):
        res = classify(F)
        res["observed_s"] = F["observed_s"]
        res["features"] = {k: v for k, v in F.items() if k not in ("psd_f",)}
        if tune_hz is not None and "f_ctr" in F:
            res["freq_hz"] = tune_hz + F["f_ctr"]
        res["lines"] = describe(res, F, tune_hz)
        return res


def _regions(psd, df, n0, thr_db=4.0, merge_hz=300.0):
    sm = np.convolve(psd, np.ones(5) / 5, "same")
    mask = (sm > n0 * 10 ** (thr_db / 10)) | (psd > n0 * 10 ** 1.2)
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    gap = max(1, int(merge_hz / df))
    cut = np.flatnonzero(np.diff(idx) > gap)
    starts = np.concatenate(([idx[0]], idx[cut + 1]))
    ends = np.concatenate((idx[cut], [idx[-1]]))
    out = []
    for s, e in zip(starts, ends):
        pw = float(np.sum(np.maximum(psd[s:e + 1] - n0, 0)) * df)
        out.append((int(s), int(e), pw))
    return out


# =============================================================================================
# classifier
# =============================================================================================
def _in_ranges(khz, ranges):
    return any(a <= khz <= b for a, b in ranges)


def classify(F) -> dict:
    """Rank the signal types that fit the measurements.  Returns dict(ranking, best, details)."""
    C = {}                                   # name -> [score, reasons, extra]

    def add(name, score, why, **extra):
        score = float(max(0.0, min(1.0, score)))
        if score > 0.01:
            C[name] = [score, why, extra]

    tune = F.get("tune_hz")
    f_abs = (tune + F["f_ctr"]) if (tune is not None and "f_ctr" in F) else None
    khz = f_abs / 1e3 if f_abs else None
    W = F.get("wide")

    # ---- wide FM / HD Radio (from the raw I/Q)
    if W and W["obw"] > 90e3 and W["peak_db"] > 15:
        s = trap(W["obw"], 90e3, 130e3, 230e3, 300e3) * trap(W["peak_db"], 10, 25, 200, 400)
        if khz and 87.5e3 <= khz <= 108.1e3:
            s = min(1.0, s * 1.15 + 0.05)
        add("Wideband FM (broadcast)", s, [f"occupied bandwidth {W['obw'] / 1e3:.0f} kHz"],
            category="broadcast", users="FM broadcast station")
        if "hd_up_db" in W and s > 0.4:
            hd = min(W["hd_up_db"], W["hd_dn_db"])
            bal = abs(W["hd_up_db"] - W["hd_dn_db"])
            hs = trap(hd, 4, 9, 60, 80) * trap(bal, -1, 0, 4, 9) * trap(W["hd_flat_up"] + W["hd_flat_dn"], 0, 0, 5, 12)
            add("HD Radio (hybrid FM + digital)", hs * 0.95, [
                f"flat digital sidebands {W['hd_up_db']:.0f} / {W['hd_dn_db']:.0f} dB above noise at 135-195 kHz"],
                category="broadcast", users="US/Canada FM broadcasters (iBiquity HD Radio, NRSC-5)")
    # ---- radar / sounder: short wide-band pulses repeating at a fixed rate
    P = F.get("pulse")
    if P and P["line"] and P["crest"] > 5 and P["duty"] < 0.25 and P["line"][1] > 16:
        s = trap(P["crest"], 4, 10, 1e9, 2e9) * trap(P["line"][1], 14, 24, 300, 500) * trap(P["duty"], -1, 0, 0.1, 0.25)
        if "obw" in F and not F.get("none") and F["obw"] < 2500:
            s *= 0.3                                       # a narrow keyed signal, not a wide pulse
        add("Pulsed radar / chirp sounder", s, [f"pulses repeat at {P['line'][0]:.1f} Hz, "
                                                f"{P['crest']:.0f}x stronger than the gaps"],
            category="military", users="Over-the-horizon radar, ionospheric sounders (various countries)",
            speed=f"{P['line'][0]:.1f} pulses/s")
    narrow_ok = "obw" in F and not F.get("none")
    if not narrow_ok:
        return _rank(C, F, none=not C)

    obw, obf = F["obw"], F["obw_fine"]
    env, pv = F.get("env_mod", 0.0), F.get("pow_var", 0.0)
    duty, cr = F["duty"], F["carrier_ratio"]
    lev, nlev = F.get("levels", []), len(F.get("levels", []))
    lfr = F.get("level_frac", 0.0)
    tones = F.get("tones", [])
    baud = F.get("baud") or {}
    brate = baud.get("rate")
    bstd = baud.get("std")
    psk = F.get("psk") or {}
    cw = F.get("cw")
    slot = F.get("slot") or {}
    per = F.get("period") or {}
    fstd = F.get("f_std", 0.0)
    snr = F["snr2500"]
    const_env = trap(env, -1.0, -0.5, 0.35, 0.9)

    # tone spacing (median) of the fine spectrum
    tf = sorted(t[0] for t in tones)
    spacing = reg = None
    if len(tf) >= 3:
        d = np.diff(tf)
        spacing = float(np.median(d))
        reg = float(np.std(d) / max(np.mean(d), 1e-9))

    def slot_fit(period, on_lo, on_hi, ph_lo=-1.0, ph_hi=2.5):
        """1.0 = keyed on the right UTC slots, 0.75 = not known yet, 0.3 = known and wrong."""
        need = 2 if period < 30 else 1
        if not slot or not slot.get("keyed") or "on_med" not in slot or slot.get("n_on", 0) < need:
            return 0.75 if slot.get("span_s", 0) < 2.4 * period + 5 else 0.45
        al = slot.get(f"align{period:g}")
        if not al:
            return 0.3
        ph = al["phase_s"] - (period if al["phase_s"] > period / 2 else 0.0)
        ok = on_lo <= slot["on_med"] <= on_hi and al["std_s"] < 1.2 and al["frac"] >= 0.7 and ph_lo <= ph <= ph_hi
        return 1.0 if ok else 0.3

    # ---- CW
    if cw:
        s = trap(obf, 0, 0, 160, 420) * trap(cw["ratio"], 1.4, 2.3, 4.2, 6.0) * trap(duty, 0.03, 0.08, 0.85, 0.99)
        s *= trap(cw["wpm"], 3, 8, 45, 70)
        add("CW (Morse code)", s, [f"keyed carrier, {cw['wpm']:.0f} WPM (dot {cw['dot_s'] * 1000:.0f} ms), "
                                   f"dash/dot {cw['ratio']:.1f}"], category="amateur",
            users="Amateur, beacons, some utility", speed=f"{cw['wpm']:.0f} WPM")

    # ---- steady carrier / tone
    if obf < 40 and not cw and const_env > 0.6:
        add("Unmodulated carrier / tone", 0.55 * trap(obf, 0, 0, 20, 60) * trap(duty, 0.7, 0.95, 1.1, 1.2),
            ["narrow steady carrier, no keying"], category="other",
            users="Beacon, carrier, or spur")

    # ---- FT8 / FT4 / WSPR
    dlog = slot.get("duty_log") if slot.get("keyed") else None
    sp_ft8 = (1.0 if abs(spacing - 6.25) < 1.6 else 0.6) if spacing else 1.0
    s = trap(obf, 22, 40, 64, 100) * const_env * sp_ft8 * slot_fit(15.0, 10, 14.5)
    s *= trap(dlog, 0.3, 0.6, 1.0, 1.1) if dlog is not None else 0.85
    add("FT8 (8-GFSK weak-signal digital)", s, [f"{obf:.0f} Hz wide, {len(tones)} tones" +
                                                  (f", spacing {spacing:.2f} Hz" if spacing else "")],
        category="amateur", users="Amateur radio (FT8 on e.g. 14.074 MHz)", speed="6.25 baud (15 s slots)")
    sp_ft4 = (1.0 if abs(spacing - 20.83) < 4.0 else 0.6) if spacing else 1.0
    s = trap(obf, 55, 72, 105, 150) * const_env * sp_ft4 * slot_fit(7.5, 3, 5.6)
    s *= trap(dlog, 0.3, 0.5, 0.8, 0.95) if dlog is not None else 0.85
    add("FT4 (4-GFSK weak-signal digital)", s, [f"{obf:.0f} Hz wide"], category="amateur",
        users="Amateur radio (FT4 contest mode)", speed="23.4 baud (7.5 s slots)")
    s = trap(obf, 1.5, 3.5, 13, 30) * const_env * slot_fit(120.0, 100, 118)
    s *= trap(dlog, 0.4, 0.7, 1.0, 1.1) if dlog is not None else 0.85
    add("WSPR (weak signal beacon)", s, [f"only {obf:.0f} Hz wide, steady" ], category="amateur",
        users="Amateur WSPR propagation beacons (e.g. 14.0956 MHz)", speed="1.46 baud (2 min slots)")

    # ---- RTTY / FSK
    if nlev == 2 and lfr > 0.35:
        shift = abs(lev[1] - lev[0])
        s = trap(shift, 40, 80, 900, 1300) * trap(lfr, 0.3, 0.6, 1.1, 1.2) * const_env * trap(obw, 80, 150, 1400, 2200)
        if cw:
            s *= 0.5
        label, who = "FSK / RTTY", "Teleprinter / data"
        b = bstd or (brate if brate else None)
        if shift and 150 <= shift <= 190 and bstd in (45.45, 50.0):
            label, who = f"RTTY {bstd:g} Bd / {shift:.0f} Hz shift", "Amateur RTTY, weather/press teleprinter"
        elif shift and 150 <= shift <= 190 and bstd == 100.0:
            label, who = "SITOR-B / NAVTEX-type 100 Bd FSK", "Maritime safety (NAVTEX) or SITOR-B"
            if khz and any(abs(khz - n) < 3 for n in NAVTEX_KHZ):
                s = min(1.0, s * 1.15)
                label = "NAVTEX (SITOR-B 100 Bd)"
        elif shift and 380 <= shift <= 480:
            label, who = f"FSK {bstd or ''} / {shift:.0f} Hz shift".replace("  ", " "), "Commercial / maritime teleprinter"
        add(label, s, [f"two tones {shift:.0f} Hz apart" + (f", {b:.2f} baud" if b else ""),
                       "constant amplitude"], category="amateur" if "RTTY" in label else "utility",
            users=who, speed=(f"{b:.2f} baud" if b else None), shift=shift)

    # ---- generic multi-tone FSK
    if len(tones) >= 3 and spacing and reg is not None and reg < 0.2 and const_env > 0.5 and obw < 2500 \
            and F["snr_obw"] > 8:
        s = 0.4 * trap(len(tones), 2, 3, 40, 70) * trap(reg, -1, 0, 0.12, 0.25)
        add("Multi-tone FSK (MFSK)", s, [f"{len(tones)} equally spaced tones ({spacing:.1f} Hz)"],
            category="other", users="Digital modes (MFSK / Olivia / similar)", speed=f"~{spacing:.1f} baud?")

    # ---- PSK31 and friends
    if psk:
        p2, p4 = psk.get(2, 0), psk.get(4, 0)
        s = trap(obf, 15, 30, 170, 330) * trap(p2, 12, 22, 200, 400) * trap(brate or 0, 15, 28, 135, 180)
        s *= 1.0 if p2 > p4 + 3 else 0.7
        if s > 0:
            nm = "BPSK (PSK31/63 family)"
            if bstd == 31.25:
                nm = "PSK31 (BPSK 31.25 Bd)"
            add(nm, s, [f"{obf:.0f} Hz wide, phase-reversal line (x2) {p2:.0f} dB, baud {brate:.1f}"],
                category="amateur", users="Amateur radio keyboard-to-keyboard", speed=f"{brate:.1f} baud")

    # ---- fax
    fz = per.get("freq")
    if obw > 550 and fstd > 150 and const_env > 0.5:
        line_ok = trap(fz[1], 8, 16, 200, 400) if fz else 0.0
        rate = fz[0] if fz else None
        s = trap(obw, 500, 800, 1500, 2300) * trap(nlev, -1, 0, 4, 8) * line_ok
        if rate is not None and not any(abs(rate - h) < 0.12 for h in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0)):
            s *= 0.4
        add("Weather fax (HF radiofax)", s, [f"audio swept over {obw:.0f} Hz, line rate {rate:.2f} Hz" if rate else
                                              f"swept {obw:.0f} Hz"],
            category="utility", users="Meteorological services (weather charts)",
            speed=(f"{rate * 60:.0f} lines/min" if rate else None))

    # ---- AM / SSB / FM voice and broadcast
    voice = trap(pv, 2.0, 4.0, 30, 40)
    am_sym = trap(abs(F["sideband_db"]), -1, 0, 4.0, 10.0)
    if cr > 0.15 and obw > 300 and env > 0.015:
        s = trap(cr, 0.1, 0.25, 0.95, 1.1) * trap(obw, 300, 1500, 24000, 40000) * am_sym * trap(env, 0.01, 0.04, 20, 40)
        nm, who = "AM (carrier + two sidebands)", "AM voice / broadcast"
        if khz and _in_ranges(khz, SW_BROADCAST) and obw > 4500:
            nm, who = "AM broadcast", "Shortwave / medium wave broadcaster"
        if khz and any(abs(khz - t) < 1.5 for t in TIME_STATIONS):
            nm, who = "AM time signal (WWV/WWVH-type)", "NIST/other time and frequency station"
        add(nm, s, [f"carrier holds {cr * 100:.0f}% of the power, sidebands {obw / 2:.0f} Hz each side"],
            category="broadcast", users=who)
        if khz and abs(khz - BUZZER_KHZ) < 3.0:
            pr = per.get("slow")
            pat = bool(pr and 0.15 < pr[0] < 1.5 and pr[1] > 12)
            add("Russian 'Buzzer' (UVB-76) pattern", 0.75 if pat else 0.35, [
                f"AM carrier on {khz:.1f} kHz, the Buzzer's frequency" +
                (f"; buzz repeats every {1 / pr[0]:.1f} s" if pat else "; no regular buzz seen")],
                category="military", users="Russian military (frequency match; pattern from memory)",
                country="Russia")
    if cr < 0.12 and voice > 0.3 and obw > 1500:
        s = trap(obw, 1400, 2200, 3600, 5200) * voice * trap(env, 0.15, 0.5, 8, 20)
        side = "USB (upper sideband)" if F["sideband_db"] > 0 and F["f_lo"] > -300 else (
            "LSB (lower sideband)" if F["f_hi"] < 300 else "SSB")
        add(f"SSB voice ({side.split()[0]})", s, [f"{obw:.0f} Hz wide, no carrier, speech-like level changes"],
            category="utility", users="Amateur, marine, aviation, military and commercial HF voice")
    if const_env > 0.5 and env < 0.02 and obw > 4500 and fstd > 0.08 * obw and fstd > 300:
        s = trap(obw, 4000, 6500, 17000, 30000) * trap(fstd / obw, 0.05, 0.1, 0.9, 1.5)
        add("NFM (narrow FM voice/data)", s, [f"{obw / 1e3:.1f} kHz wide, constant amplitude"], category="utility",
            users="Land mobile, amateur VHF, marine, public service")

    # ---- OFDM / flat-topped digital broadcast
    if obw > 3000 and not nlev > 3:
        flat = trap(F["flat_db"], -1, 0, 3.0, 6.0)
        s = flat * trap(env, 0.4, 0.7, 1.4, 2.2) * trap(obw, 3000, 4500, 21500, 30000) * trap(pv, -1, 0, 3.0, 6.0) \
            * trap(cr, -1, 0, 0.1, 0.3)
        nm = "OFDM digital (DRM-like)"
        if s > 0:
            near = [w for w in (4.5, 5, 9, 10, 18, 20) if abs(obw / 1e3 - w) < 0.18 * w]
            if near:
                s = min(1.0, s * 1.2)
                nm = f"DRM-style OFDM ({near[0]:g} kHz channel)"
        add(nm, s, [f"flat-topped {obw / 1e3:.1f} kHz, noise-like amplitude"], category="broadcast",
            users="Digital Radio Mondiale or other OFDM modem")

    # ---- military / government modems
    if lev and nlev >= 4 and obw > 1200:
        sp = np.median(np.diff(sorted(lev))) if nlev >= 3 else 0
        s = trap(nlev, 3, 6, 10, 13) * trap(sp, 150, 220, 290, 380) * trap(obw, 1400, 1900, 3000, 3900) * const_env
        s *= trap(brate or 0, 85, 110, 145, 180) if brate else 0.6
        add("ALE (MIL-STD-188-141 automatic link establishment)", s, [
            f"{nlev} tone positions, ~{sp:.0f} Hz apart, {obw / 1e3:.1f} kHz wide" +
            (f", {brate:.0f} baud" if brate else "")], category="military",
            users="US/NATO military, government, aid and amateur networks (country not identifiable from the waveform)",
            speed="125 baud, 8-FSK")
    if psk and obw > 1800:
        p8 = psk.get(8, 0)
        s = trap(obw, 1800, 2400, 3500, 4300) * trap(p8, 12, 20, 300, 500) * trap(env, -0.3, 0.0, 0.7, 1.1) * trap(cr, -1, 0, 0.1, 0.3)
        sp = 1.0 if (brate and bstd == 2400.0) else (0.6 if not brate else 0.5)
        add("HF serial-tone 8-PSK modem (STANAG 4285 / MIL-STD-188-110 type)", s * sp, [
            f"single carrier {obw / 1e3:.1f} kHz wide, 8-PSK line (x8) {p8:.0f} dB" +
            (f", {brate:.0f} symbols/s" if brate else "")], category="military",
            users="NATO and allied military / government HF data (country not identifiable from the waveform)",
            speed=(f"{brate:.0f} symbols/s" if brate else "2400 symbols/s?"))
    cb = F.get("comb")
    if cb and obw > 1200:
        s = trap(cb["spacing"], 95, 105, 116, 128) * trap(cb["strength"], 0.1, 0.25, 5, 6) * trap(obw, 1300, 1900, 3600, 4400)
        s *= trap(cb["lines"], 8, 12, 24, 36) * trap(env, -0.2, 0.0, 1.8, 2.6) * 0.9
        add("Multi-tone parallel HF modem (Link 11-type)", s, [
            f"~{cb['lines']} evenly spaced tones, {cb['spacing']:.0f} Hz apart, across {obw / 1e3:.1f} kHz"],
            category="military",
            users="NATO naval data link (Link 11 / CLEW) - waveform from memory, medium certainty",
            speed="45.45 or 75 baud on ~16 tones")

    return _rank(C, F)


_CAT = {"amateur": "Amateur radio", "broadcast": "Broadcast", "utility": "Utility / commercial",
        "military": "Military / government", "other": "Other"}


def _fmt_hz(hz: float, digits: int = 2) -> str:
    a = abs(hz)
    if a >= 1e6:
        return f"{hz / 1e6:.{max(digits, 4)}f} MHz"
    if a >= 1e3:
        return f"{hz / 1e3:.{digits}f} kHz"
    return f"{hz:.0f} Hz" if a >= 100 else f"{hz:.1f} Hz"


def describe(res, F, tune_hz) -> list[tuple[str, str]]:
    """(label, value) lines for the details panel."""
    best = res["best"]
    out = []
    W = F.get("wide")
    wide_best = best["name"].startswith(("Wideband FM", "HD Radio")) and W
    if wide_best:
        f_ctr, bw, snr = W["f_ctr"], W["obw"], W["snr_db"]
    elif "f_ctr" in F:
        f_ctr, snr = F["f_ctr"], F["snr2500"]
        bw = F["obw_fine"] if F.get("obw_fine", F["obw"]) < 400 else F["obw"]
    else:
        out.append(("Signal strength", f"peak {F.get('peak_snr_db', 0):.0f} dB over the noise" if
                    "peak_snr_db" in F else "-"))
        out.append(("Observed", f"{F['observed_s']:.0f} s"))
        return out
    if tune_hz is not None:
        out.append(("Frequency", f"{_fmt_hz(tune_hz + f_ctr)}  ({f_ctr:+.0f} Hz from the tuned frequency)"))
    else:
        out.append(("Frequency", f"{f_ctr:+.0f} Hz from the tuned frequency"))
    out.append(("Bandwidth", _fmt_hz(bw, 1) + (" (99% of the power)" if not wide_best else "")))
    sp = best.get("speed")
    bd = F.get("baud")
    if sp:
        out.append(("Speed", sp))
    elif bd and not wide_best and best["name"] not in ("Noise / no signal",) and F.get("level_frac", 0) > 0.5:
        out.append(("Speed", f"about {bd['rate']:.1f} baud" + (f" ({bd['std']:g} Bd)" if bd["std"] else "")))
    if not wide_best and F.get("n_signals") is not None:
        lev, tones = F.get("levels", []), F.get("tones", [])
        weak = best["name"].startswith(("FT8", "FT4", "WSPR"))
        if best.get("shift"):
            out.append(("Tone shift", f"{best['shift']:.0f} Hz between two tones"))
        elif weak:
            out.append(("Tones", {"FT8": "8 tones, 6.25 Hz apart", "FT4": "4 tones, 20.8 Hz apart",
                                  "WSPR": "4 tones, 1.46 Hz apart"}[best["name"][:4].strip()]))
        elif len(lev) >= 3:
            out.append(("Tones", f"{len(lev)} distinct frequencies, ~{np.median(np.diff(sorted(lev))):.0f} Hz apart"))
        elif len(tones) >= 3:
            d = np.diff(sorted(t[0] for t in tones))
            out.append(("Tones", f"{len(tones)} lines, ~{np.median(d):.1f} Hz apart"))
        if F.get("carrier_ratio", 0) > 0.15 and F["obw"] > 300:
            out.append(("Carrier", f"present, {F['carrier_ratio'] * 100:.0f}% of the power"))
        psk = F.get("psk") or {}
        if psk and max(psk.values()) > 20 and "PSK" in best["name"]:
            k = max(psk, key=psk.get)
            out.append(("Phase modulation", {2: "BPSK-like", 4: "QPSK-like", 8: "8-PSK-like"}[k] +
                        f" (x{k} line {psk[k]:.0f} dB)"))
    out.append(("Signal strength", f"{snr:+.0f} dB in 2.5 kHz"))
    if not wide_best:
        sl = F.get("slot") or {}
        if sl.get("keyed") and "on_med" in sl:
            txt = f"on {sl['on_med']:.1f} s" + (f", repeats every {sl['period']:.1f} s" if "period" in sl else "")
            for per in (7.5, 15.0, 60.0, 120.0):
                al = sl.get(f"align{per:g}")
                if al and al["std_s"] < 1.2 and al["frac"] >= 0.7 and (
                        abs(sl.get("period", per) - per) < 0.1 * per) and sl["on_med"] < per:
                    txt += f", starts on the UTC {per:g} s slots"
                    break
            out.append(("Timing", txt))
        elif F.get("duty", 1) < 0.9 and F.get("cw"):
            out.append(("Keying", f"on/off keyed, {F['duty'] * 100:.0f}% on"))
        elif F["observed_s"] < 40 and best.get("category") == "amateur":
            out.append(("Timing", "watch for 30 s - 4 min to check the time slots"))
        out.append(("Amplitude", "constant (FM / FSK / PSK-like)" if F.get("env_mod", 0) < 0.15 else
                    ("varies a little" if F.get("env_mod", 0) < 0.6 else "varies strongly (voice / multi-tone)")))
    if best.get("users"):
        out.append(("Typical users", best["users"]))
    if best.get("country"):
        out.append(("Country", best["country"]))
    elif best.get("category") == "military":
        out.append(("Country", "not identifiable from the waveform alone"))
    if best.get("why"):
        out.append(("Evidence", "; ".join(best["why"])))
    if F.get("n_signals", 0) > 1:
        out.append(("Other signals", f"{F['n_signals'] - 1} more in the search window"))
    out.append(("Observed", f"{F['observed_s']:.0f} s"))
    return out


def _rank(C, F, none=False):
    if none or not C:
        s_none = 1.0
        why = ["nothing stands clearly above the noise in the search window"] if none else \
              ["measurements do not match any known pattern"]
        C = dict(C)
        C["Noise / no signal" if none else "Unknown signal"] = [s_none * (0.9 if none else 0.2), why,
                                                                dict(category="other")]
    tot = sum(v[0] for v in C.values()) + (0.0 if none else 0.1)
    items = sorted(C.items(), key=lambda kv: -kv[1][0])
    ranking = []
    for name, (sc, why, extra) in items:
        ranking.append(dict(name=name, score=sc, conf=sc / tot, why=why, **extra))
    best = ranking[0]
    if not none and best["score"] < 0.12:
        ranking.insert(0, dict(name="Unknown signal", score=0.2, conf=0.25, why=["no pattern fits well"],
                               category="other"))
        best = ranking[0]
    return dict(ranking=ranking[:7], best=best, category=_CAT.get(best.get("category", "other"), "Other"))


# =============================================================================================
# engine wrapper
# =============================================================================================
class SignalID:
    """Runs a SignalAnalyzer on its own thread, fed with the I/Q blocks of the engine."""

    def __init__(self, emit, window_hz: float = 10000.0):
        self.emit = emit
        self.window_hz = float(window_hz)
        self.q: queue.Queue = queue.Queue(maxsize=60)
        self._stop = False
        self.dropped = 0
        self._key = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="sdrspec-sigid")
        self._thread.start()

    def set_window(self, hz: float):
        self.window_hz = float(hz)

    def feed(self, iq, offset_hz, fs, center_hz, tune_hz, t):
        try:
            self.q.put_nowait((iq, float(offset_hz), float(fs), float(center_hz), float(tune_hz), t))
        except queue.Full:
            self.dropped += len(iq)

    def close(self):
        self._stop = True                      # the worker is a daemon thread and ends within 0.2 s

    def _run(self):
        an = SignalAnalyzer(FS, self.window_hz)
        mixer = rs = None
        fs_in = None
        wide_acc, wide_n, wide_wait = None, 0, 0
        last = 0.0
        key = None
        while not self._stop:
            try:
                iq, off, fs, center, tune, t = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if fs != fs_in:
                    fs_in = fs
                    fs_a = min(FS, fs)
                    mixer, rs = Mixer(fs), StreamResampler(fs, fs_a)
                    an = SignalAnalyzer(fs_a, self.window_hz)
                    wide_acc, wide_n, key = None, 0, None
                if key is None or abs(tune - key[0]) > 0.5 or abs(center - key[1]) > 0.5:
                    key = (tune, center)                       # retuned: the history is no use any more
                    an.reset()
                    wide_acc, wide_n, wide_wait = None, 0, int(0.3 * fs)
                    rs = StreamResampler(fs, an.fs)
                an.set_window(self.window_hz)
                y = rs.process(mixer.process(iq, off))
                an.push(y, t)
                # wide spectrum of the raw I/Q (for FM broadcast / HD Radio)
                wide_wait -= len(iq)
                if fs >= 400e3 and wide_wait <= 0 and len(iq) >= 4096:
                    wide_wait = int(0.2 * fs)
                    w = np.hanning(4096)
                    p = np.abs(np.fft.fftshift(np.fft.fft(iq[:4096] * w))) ** 2 / (fs * np.sum(w ** 2))
                    wide_acc = p if wide_acc is None else 0.85 * wide_acc + 0.15 * p
                    wide_n += 1
                    if wide_n >= 8:
                        fr = np.fft.fftshift(np.fft.fftfreq(4096, 1 / fs)) - off
                        an.wide = (fr, wide_acc)
                now = time.monotonic()
                if now - last >= 2.0:
                    last = now
                    res = an.analyze(tune, dc_hz=-off)
                    if res is not None:
                        res["tune_hz"] = tune
                        self.emit("sigid", res)
            except Exception:
                import traceback
                self.emit("error", "signal ID: " + traceback.format_exc())
                time.sleep(1.0)
