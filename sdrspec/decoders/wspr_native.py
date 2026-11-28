"""Built-in WSPR-2 encoder and decoder (no WSJT-X needed).

Protocol: 50-bit message -> K=32, r=1/2 convolutional code (162 bits) ->
bit-reversal interleave -> 162 4-FSK symbols, symbol = sync + 2*data,
tone spacing 12000/8192 = 1.465 Hz, 0.683 s/symbol, starting 1 s after an
even UTC minute.  Decoding: candidate search on an averaged spectrum,
sync search over time / frequency / drift, soft symbols, Fano sequential
decoder, message unpack (types 1, 2 and 3).

This is a compact decoder; WSJT-X's wsprd goes a few dB deeper (multiple
passes with signal subtraction, deeper search).
"""
from __future__ import annotations

import math
import re

import numpy as np
from scipy import signal

FS = 12000
DEC = 32
FSB = FS / DEC                 # 375 Hz baseband rate
NSPS = 256                     # samples / symbol at 375 Hz
TONE = FSB / NSPS              # 1.4648 Hz
NSYM = 162
POLY1, POLY2 = 0xF2D05351, 0xE4613C47
F_AUDIO = 1500.0               # WSPR sub-band centre in the audio

SYNC = np.array([
    1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0,
    0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1,
    1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1,
    1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1,
    0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0,
    1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0], np.int8)
assert len(SYNC) == NSYM

PERM = [r for r in (int(f"{i:08b}"[::-1], 2) for i in range(256)) if r < NSYM]   # coded bit -> symbol
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ "
VALID_DBM = {d for d in range(61) if d % 10 in (0, 3, 7)}


# ----------------------------------------------------------------------------- packing

def _code(ch: str) -> int:
    return CHARS.index(ch)


def pack_call(call: str) -> int:
    c = call.upper().strip()
    if len(c) >= 2 and c[1].isdigit() and not (len(c) > 2 and c[2].isdigit()):
        c = " " + c
    c = c.ljust(6)
    if len(c) != 6 or not c[2].isdigit() or any(_code(ch) < 10 for ch in c[3:]) or c[1] == " ":
        raise ValueError(f"cannot pack callsign {call!r}")
    n = _code(c[0])
    n = n * 36 + _code(c[1])
    n = n * 10 + _code(c[2])
    for ch in c[3:]:
        n = n * 27 + _code(ch) - 10
    return n


def pack_grid_power(grid: str, dbm: int) -> int:
    g = grid.upper()
    m = (179 - 10 * (ord(g[0]) - 65) - int(g[2])) * 180 + 10 * (ord(g[1]) - 65) + int(g[3])
    return m * 128 + dbm + 64


def _parity(x: int) -> int:
    return x.bit_count() & 1


def conv_encode(bits) -> list[int]:
    st, out = 0, []
    for b in bits:
        st = ((st << 1) | b) & 0xFFFFFFFF
        out += [_parity(st & POLY1), _parity(st & POLY2)]
    return out


def _bits50(n: int, m: int) -> list[int]:
    return [(n >> (27 - i)) & 1 for i in range(28)] + [(m >> (21 - i)) & 1 for i in range(22)]


def encode(call: str, grid: str, dbm: int) -> np.ndarray:
    """Type-1 message -> 162 channel symbols (0..3)."""
    return encode_nm(pack_call(call), pack_grid_power(grid, dbm))


def encode_type3(call: str, grid6: str, dbm: int) -> np.ndarray:
    """Type-3 message (hashed callsign + 6-character locator)."""
    g = grid6.upper()
    return encode_nm(pack_call(g[1:] + g[0]), (call_hash(call.upper()) << 7) + (-(dbm + 1) + 64))


def encode_nm(n: int, m: int) -> np.ndarray:
    coded = conv_encode(_bits50(n, m) + [0] * 31)
    data = np.zeros(NSYM, np.int8)
    for p, b in enumerate(coded):
        data[PERM[p]] = b
    return SYNC + 2 * data


def synthesize(symbols, f_center=1500.0, fs=FS, start=1.0, total=120.0, amp=1.0, drift=0.0):
    """Continuous-phase 4-FSK audio; tone k at f_center + (k-1.5)*TONE (+ linear drift, Hz total)."""
    nsps = int(round(fs / TONE))          # 8192 at 12 kHz
    f = np.repeat(f_center + (np.asarray(symbols) - 1.5) * TONE, nsps)
    f = f + drift * (np.arange(len(f)) / len(f) - 0.5)
    phase = 2 * np.pi * np.cumsum(f) / fs
    out = np.zeros(int(total * fs))
    i0 = int(start * fs)
    out[i0:i0 + len(phase)] = amp * np.sin(phase)[:len(out) - i0]
    return out


# ----------------------------------------------------------------------------- unpacking

def _unpack_call_raw(n: int) -> str | None:
    if n >= 262177560:
        return None
    s = [""] * 6
    for i in (5, 4, 3):
        s[i] = CHARS[n % 27 + 10]
        n //= 27
    s[2] = CHARS[n % 10]
    n //= 10
    s[1] = CHARS[n % 36]
    n //= 36
    if n >= 37:
        return None
    s[0] = CHARS[n]
    return "".join(s)


def _unpack_grid(ngrid: int) -> str | None:
    if ngrid >= 32400:
        return None
    q, r = divmod(ngrid, 180)
    a, c = divmod(179 - q, 10)
    b, d = divmod(r, 10)
    if not (0 <= a < 18 and 0 <= b < 18):
        return None
    return f"{chr(65 + a)}{chr(65 + b)}{c}{d}"


def _unpack_pfx(n3: int, call: str) -> str:
    if n3 < 60000:
        p = ""
        for _ in range(3):
            p = CHARS[n3 % 37] + p
            n3 //= 37
        return f"{p.strip()}/{call}"
    nc = n3 - 60000
    if nc < 10:
        return f"{call}/{nc}"
    if nc < 36:
        return f"{call}/{chr(nc - 10 + 65)}"
    return f"{call}/{(nc - 36) // 10}{(nc - 36) % 10}"


def _rot(x, k):
    return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF


def hashlittle(key: bytes, initval: int) -> int:
    """Bob Jenkins lookup3 hashlittle (used by WSPR for hashed callsigns)."""
    M = 0xFFFFFFFF
    a = b = c = (0xDEADBEEF + len(key) + initval) & M
    k, n = key, len(key)
    while n > 12:
        a = (a + k[0] + (k[1] << 8) + (k[2] << 16) + (k[3] << 24)) & M
        b = (b + k[4] + (k[5] << 8) + (k[6] << 16) + (k[7] << 24)) & M
        c = (c + k[8] + (k[9] << 8) + (k[10] << 16) + (k[11] << 24)) & M
        a = (a - c) & M; a ^= _rot(c, 4); c = (c + b) & M    # noqa: E702
        b = (b - a) & M; b ^= _rot(a, 6); a = (a + c) & M    # noqa: E702
        c = (c - b) & M; c ^= _rot(b, 8); b = (b + a) & M    # noqa: E702
        a = (a - c) & M; a ^= _rot(c, 16); c = (c + b) & M   # noqa: E702
        b = (b - a) & M; b ^= _rot(a, 19); a = (a + c) & M   # noqa: E702
        c = (c - b) & M; c ^= _rot(b, 4); b = (b + a) & M    # noqa: E702
        k, n = k[12:], n - 12
    if n == 0:
        return c
    w = [0, 0, 0]
    for i in range(n):
        w[i // 4] += k[i] << (8 * (i % 4))
    a, b, c = (a + w[0]) & M, (b + w[1]) & M, (c + w[2]) & M
    c ^= b; c = (c - _rot(b, 14)) & M    # noqa: E702
    a ^= c; a = (a - _rot(c, 11)) & M    # noqa: E702
    b ^= a; b = (b - _rot(a, 25)) & M    # noqa: E702
    c ^= b; c = (c - _rot(b, 16)) & M    # noqa: E702
    a ^= c; a = (a - _rot(c, 4)) & M     # noqa: E702
    b ^= a; b = (b - _rot(a, 14)) & M    # noqa: E702
    c ^= b; c = (c - _rot(b, 24)) & M    # noqa: E702
    return c


def call_hash(call: str) -> int:
    return hashlittle(call.encode(), 146) & 0x7FFF


_CALL_RE = re.compile(r"^[A-Z0-9]{1,3}[0-9][A-Z0-9]{0,3}[A-Z]$")


def unpack(bits: list[int], hashes: dict | None = None) -> dict | None:
    n = int("".join(map(str, bits[:28])), 2)
    m = int("".join(map(str, bits[28:50])), 2)
    raw = _unpack_call_raw(n)
    if raw is None:
        return None
    call = raw.strip()
    ntype = (m & 127) - 64
    hashes = hashes if hashes is not None else {}
    if 0 <= ntype <= 62:
        nu = ntype % 10
        if nu in (0, 3, 7):
            grid = _unpack_grid(m >> 7)
            if grid is None or not _CALL_RE.match(call):
                return None
            hashes[call_hash(call)] = call
            return dict(type=1, call=call, grid=grid, dbm=ntype, message=f"{call} {grid} {ntype}")
        nadd = nu - 7 if nu > 7 else (nu - 3 if nu > 3 else nu)
        full = _unpack_pfx((m >> 7) + 32768 * (nadd - 1), call)
        if not _CALL_RE.match(call):
            return None
        hashes[call_hash(full)] = full
        dbm = ntype - nadd
        return dict(type=2, call=full, grid="", dbm=dbm, message=f"{full} {dbm}")
    if ntype < 0:
        dbm = -(ntype + 1)
        grid6 = raw[5] + raw[:5]
        if not re.match(r"^[A-R]{2}[0-9]{2}[A-X]{2}$", grid6):
            return None
        c = hashes.get(m >> 7)
        tag = f"<{c}>" if c else "<...>"
        return dict(type=3, call=tag, grid=grid6, dbm=dbm, message=f"{tag} {grid6} {dbm}")
    return None


# ----------------------------------------------------------------------------- Fano decoder

def fano(metrics: list[list[float]], nbits: int = 81, tailbits: int = 31, delta: float = 60.0,
         maxcycles: int = 2000):
    """KA9Q-style Fano sequential decoder.  metrics[k][sym] = branch metric of
    the 2-bit code symbol `sym` at depth k.  Returns the info bits or None."""
    tail = nbits - tailbits
    gamma = [0.0] * (nbits + 1)
    enc = [0] * (nbits + 1)
    tm0, tm1, ii = [0.0] * nbits, [0.0] * nbits, [0] * nbits

    def setup(k):
        st = enc[k]
        lsym = (((st & POLY1).bit_count() & 1) << 1) | ((st & POLY2).bit_count() & 1)
        mk = metrics[k]
        if k >= tail:
            tm0[k], tm1[k] = mk[lsym], -1e30
        else:
            m0, m1 = mk[lsym], mk[lsym ^ 3]
            if m0 > m1:
                tm0[k], tm1[k] = m0, m1
            else:
                tm0[k], tm1[k] = m1, m0
                enc[k] = st | 1
        ii[k] = 0

    k, t = 0, 0.0
    setup(0)
    for _ in range(maxcycles * nbits):
        ngamma = gamma[k] + (tm1[k] if ii[k] else tm0[k])
        if ngamma >= t:
            if gamma[k] < t + delta:
                while ngamma >= t + delta:
                    t += delta
            gamma[k + 1] = ngamma
            enc[k + 1] = (enc[k] << 1) & 0xFFFFFFFF
            k += 1
            if k == nbits:
                return [enc[j] & 1 for j in range(tail)]
            setup(k)
            continue
        while True:
            if k == 0 or gamma[k - 1] < t:
                t -= delta
                if ii[k]:
                    ii[k] = 0
                    enc[k] ^= 1
                break
            k -= 1
            if k < tail and ii[k] != 1:
                ii[k] = 1
                enc[k] ^= 1
                break
    return None


# ----------------------------------------------------------------------------- decoder

def _baseband(audio: np.ndarray) -> np.ndarray:
    n = np.arange(len(audio))
    z = audio.astype(np.float64) * np.exp(-2j * np.pi * F_AUDIO * n / FS)
    return signal.resample_poly(z, 1, DEC)


def _candidates(zb, fmin, fmax, max_cand, min_snr):
    nfft, step = 512, 128
    nseg = (len(zb) - nfft) // step + 1
    idx = np.arange(nseg)[:, None] * step + np.arange(nfft)
    S = np.fft.fftshift(np.mean(np.abs(np.fft.fft(zb[idx] * np.hanning(nfft), axis=1)) ** 2, axis=0))
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / FSB))
    sm = np.convolve(S, np.ones(7), "same")
    band = (f >= fmin) & (f <= fmax)
    noise = np.percentile(sm[band], 30)
    df = FSB / nfft
    snr = 10 * np.log10(np.maximum(sm / noise - 1, 1e-6)) - 10 * np.log10(2500 / (7 * df))
    peaks = [i for i in np.flatnonzero(band)[1:-1]
             if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and snr[i] >= min_snr]
    peaks.sort(key=lambda i: -sm[i])
    out = []
    for i in peaks:
        if all(abs(f[i] - c[0]) > 3 * TONE for c in out):
            out.append((float(f[i]), float(snr[i])))
        if len(out) >= max_cand:
            break
    return out


def _tone_amps(zf: np.ndarray) -> np.ndarray:
    """|DFT| of every 256-sample window at the four tone frequencies -> (4, N-255)."""
    n = np.arange(len(zf))
    out = []
    for k in range(4):
        w = zf * np.exp(-2j * np.pi * (k - 1.5) * TONE * n / FSB)
        c = np.concatenate(([0], np.cumsum(w)))
        out.append(np.abs(c[NSPS:] - c[:-NSPS]))
    return np.array(out)


_SGN = (2.0 * SYNC - 1.0)


def _sync_search(zb, t, f0, drifts, foffs, lag_step=4):
    span = NSPS * NSYM
    lags = np.arange(0, len(zb) - span + 1, lag_step)
    if not len(lags):
        return None
    idx = lags[:, None] + NSPS * np.arange(NSYM)
    best = (-1.0,)
    tmid = 1.0 + span / FSB / 2
    T = span / FSB
    for d in drifts:
        zd = zb * np.exp(-1j * np.pi * d / T * (t - tmid) ** 2)
        for fo in foffs:
            fc = f0 + fo
            a = _tone_amps(zd * np.exp(-2j * np.pi * fc * t))
            A = a[:, idx]                                     # (4, nlags, 162)
            ss = np.sum((A[1] + A[3] - A[0] - A[2]) * _SGN, axis=1) / (np.sum(A, axis=(0, 2)) + 1e-30)
            j = int(np.argmax(ss))
            if ss[j] > best[0]:
                best = (float(ss[j]), fc, d, int(lags[j]), a)
    return best


def _soft_from(a, lag):
    A = a[:, lag + NSPS * np.arange(NSYM)]
    return np.where(SYNC == 1, A[3] - A[1], A[2] - A[0])


def _try_decode(soft, hashes, maxcycles):
    coded = soft[PERM]
    x = coded / (np.sqrt(np.mean(coded ** 2)) + 1e-30)
    m1 = np.mean(np.abs(x))
    var = max(np.mean(x ** 2) - m1 ** 2, 0.15)
    L = np.clip(2 * m1 * x / var, -25, 25)
    # per-bit metrics (x10): log2(2 P(b|r)) - bias
    bias = 0.45
    lp1 = -np.logaddexp(0, -L) / math.log(2)               # log2 P(1|r)
    lp0 = -np.logaddexp(0, L) / math.log(2)                # log2 P(0|r)
    m_1 = 10 * (1 + lp1 - bias)
    m_0 = 10 * (1 + lp0 - bias)
    metrics = []
    for k in range(81):
        a0, a1 = 2 * k, 2 * k + 1
        metrics.append([m_0[a0] + m_0[a1], m_0[a0] + m_1[a1], m_1[a0] + m_0[a1], m_1[a0] + m_1[a1]])
    bits = fano(metrics, maxcycles=maxcycles)
    if bits is None:
        return None
    # sanity: re-encode and compare with hard decisions
    recoded = np.array(conv_encode(bits + [0] * 31))
    errors = int(np.sum(recoded != (coded > 0)))
    if errors > 65:
        return None
    msg = unpack(bits, hashes)
    if msg:
        msg["hard_errors"] = errors
    return msg


def decode(audio: np.ndarray, dial_hz: float = 0.0, fmin: float = -150.0, fmax: float = 150.0,
           max_cand: int = 30, min_snr: float = -33.0, min_sync: float = 0.08,
           hashes: dict | None = None, maxcycles: int = 2000) -> list[dict]:
    """Decode one WSPR cycle.  `audio`: 12 kS/s real samples starting at the even
    minute (>= ~113 s).  Returns spots sorted by frequency."""
    hashes = hashes if hashes is not None else {}
    zb = _baseband(audio)
    t = np.arange(len(zb)) / FSB
    spots = []
    for f0, snr in _candidates(zb, fmin, fmax, max_cand, min_snr):
        r = _sync_search(zb, t, f0, drifts=(-4, -2, 0, 2, 4), foffs=np.arange(-0.75, 0.76, 0.25))
        if r is None or r[0] < min_sync:
            continue
        ss, fc, drift, lag, a = r
        msg = None
        for dl in (0, -8, 8, -16, 16):
            lg = lag + dl
            if 0 <= lg <= a.shape[1] - NSPS * NSYM:
                msg = _try_decode(_soft_from(a, lg), hashes, maxcycles)
                if msg:
                    lag = lg
                    break
        if not msg:
            continue
        if any(s["message"] == msg["message"] for s in spots):
            continue
        spots.append(dict(snr=int(round(snr)), dt=round(lag / FSB - 1.0, 1),
                          freq_mhz=(dial_hz + F_AUDIO + fc) / 1e6, audio_hz=F_AUDIO + fc,
                          drift=int(round(drift * 60 / (NSPS * NSYM / FSB))), sync=round(ss, 3), **msg))
    return sorted(spots, key=lambda s: s["freq_mhz"])
