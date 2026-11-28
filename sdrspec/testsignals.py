"""Synthetic test signals for every decoder (no radio needed)."""
from __future__ import annotations

import datetime as dt
import math

import numpy as np

from .decoders import wwv, wwvb


def _put(frame, value, bits):
    """bits: (pos, weight) pairs, greedy from the largest weight."""
    for pos, w in sorted(bits, key=lambda b: -b[1]):
        if value >= w:
            frame[pos] = "1"
            value -= w


def wwvb_symbols(t: dt.datetime, dut1: float = -0.2, dst=("0", "0")) -> list[str]:
    f = ["0"] * 60
    for m in wwvb.MARKERS:
        f[m] = "M"
    doy = t.timetuple().tm_yday
    _put(f, t.minute, [(1, 40), (2, 20), (3, 10), (5, 8), (6, 4), (7, 2), (8, 1)])
    _put(f, t.hour, [(12, 20), (13, 10), (15, 8), (16, 4), (17, 2), (18, 1)])
    _put(f, doy, [(22, 200), (23, 100), (25, 80), (26, 40), (27, 20), (28, 10),
                  (30, 8), (31, 4), (32, 2), (33, 1)])
    if dut1 >= 0:
        f[36], f[38] = "1", "1"
    else:
        f[37] = "1"
    _put(f, round(abs(dut1) * 10), [(40, 8), (41, 4), (42, 2), (43, 1)])
    _put(f, t.year % 100, [(45, 80), (46, 40), (47, 20), (48, 10), (50, 8), (51, 4), (52, 2), (53, 1)])
    y = t.year
    f[55] = "1" if (y % 4 == 0 and y % 100 != 0) or y % 400 == 0 else "0"
    f[57], f[58] = dst
    return f


def wwv_symbols(t: dt.datetime, dut1: float = -0.2, hole: bool = True) -> list:
    f = ["0"] * 60
    for m in wwv.MARKERS:
        f[m] = "M"
    f[0] = None if hole else "0"
    doy = t.timetuple().tm_yday
    yr = t.year % 100
    _put(f, yr % 10, [(4, 1), (5, 2), (6, 4), (7, 8)])
    _put(f, yr // 10, [(51, 1), (52, 2), (53, 4), (54, 8)])
    _put(f, t.minute % 10, [(10, 1), (11, 2), (12, 4), (13, 8)])
    _put(f, t.minute // 10, [(15, 1), (16, 2), (17, 4)])
    _put(f, t.hour % 10, [(20, 1), (21, 2), (22, 4), (23, 8)])
    _put(f, t.hour // 10, [(25, 1), (26, 2)])
    _put(f, doy % 10, [(30, 1), (31, 2), (32, 4), (33, 8)])
    _put(f, (doy // 10) % 10, [(35, 1), (36, 2), (37, 4), (38, 8)])
    _put(f, doy // 100, [(40, 1), (41, 2)])
    f[50] = "1" if dut1 >= 0 else "0"
    _put(f, round(abs(dut1) * 10), [(56, 1), (57, 2), (58, 4)])
    return f


def _seconds(start: dt.datetime, seconds: int):
    """Yield (second_start_datetime, second_of_minute) for each whole second."""
    t = start.replace(microsecond=0)
    for _ in range(seconds):
        yield t, t.second
        t += dt.timedelta(seconds=1)


def wwvb_audio(start: dt.datetime, seconds: int, fs: int = 12000, tone: float = 1000.0,
               snr_db: float = 20.0, reduced_db: float = -17.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    width = {"0": 0.2, "1": 0.5, "M": 0.8}
    low = 10 ** (reduced_db / 20)
    env = np.ones(seconds * fs)
    frames = {}
    for i, (t, s) in enumerate(_seconds(start, seconds)):
        key = t.replace(second=0)
        if key not in frames:
            frames[key] = wwvb_symbols(key)
        env[i * fs:i * fs + int(width[frames[key][s]] * fs)] = low
    n = np.arange(len(env))
    x = env * np.sin(2 * np.pi * tone * n / fs)
    noise = rng.normal(0, np.sqrt(0.5 / 10 ** (snr_db / 10)), len(x))   # SNR in full audio band
    return (0.3 * (x + noise)).astype(np.float32)


def _bcd_put(bits: dict, value: int, positions_weights):
    for pos, w in sorted(positions_weights, key=lambda b: -b[1]):
        if value >= w:
            bits[pos] = 1
            value -= w


def dcf77_symbols(minute_utc: dt.datetime, cest: bool = False) -> list[str]:
    """Frame sent during `minute_utc` (announces the following minute, local CET/CEST)."""
    local = (minute_utc + dt.timedelta(minutes=1, hours=2 if cest else 1)).replace(tzinfo=None)
    b = {i: 0 for i in range(59)}
    b[20] = 1
    b[17], b[18] = (1, 0) if cest else (0, 1)
    _bcd_put(b, local.minute, [(21, 1), (22, 2), (23, 4), (24, 8), (25, 10), (26, 20), (27, 40)])
    _bcd_put(b, local.hour, [(29, 1), (30, 2), (31, 4), (32, 8), (33, 10), (34, 20)])
    _bcd_put(b, local.day, [(36, 1), (37, 2), (38, 4), (39, 8), (40, 10), (41, 20)])
    _bcd_put(b, local.isoweekday(), [(42, 1), (43, 2), (44, 4)])
    _bcd_put(b, local.month, [(45, 1), (46, 2), (47, 4), (48, 8), (49, 10)])
    _bcd_put(b, local.year % 100, [(50, 1), (51, 2), (52, 4), (53, 8), (54, 10), (55, 20), (56, 40), (57, 80)])
    b[28] = sum(b[i] for i in range(21, 28)) % 2
    b[35] = sum(b[i] for i in range(29, 35)) % 2
    b[58] = sum(b[i] for i in range(36, 58)) % 2
    return [str(b[i]) for i in range(59)] + ["M"]


def msf_symbols(minute_utc: dt.datetime, bst: bool = False, dut1: float = -0.2) -> list[str]:
    """Frame sent during `minute_utc` (announces the following minute, GMT/BST)."""
    local = (minute_utc + dt.timedelta(minutes=1, hours=1 if bst else 0)).replace(tzinfo=None)
    a = {i: 0 for i in range(60)}
    bb = {i: 0 for i in range(60)}
    _bcd_put(a, local.year % 100, [(17, 80), (18, 40), (19, 20), (20, 10), (21, 8), (22, 4), (23, 2), (24, 1)])
    _bcd_put(a, local.month, [(25, 10), (26, 8), (27, 4), (28, 2), (29, 1)])
    _bcd_put(a, local.day, [(30, 20), (31, 10), (32, 8), (33, 4), (34, 2), (35, 1)])
    _bcd_put(a, local.isoweekday() % 7, [(36, 4), (37, 2), (38, 1)])
    _bcd_put(a, local.hour, [(39, 20), (40, 10), (41, 8), (42, 4), (43, 2), (44, 1)])
    _bcd_put(a, local.minute, [(45, 40), (46, 20), (47, 10), (48, 8), (49, 4), (50, 2), (51, 1)])
    for i, v in zip(range(52, 60), (0, 1, 1, 1, 1, 1, 1, 0)):
        a[i] = v
    n = round(abs(dut1) * 10)
    for i in range(n):
        bb[(1 if dut1 > 0 else 9) + i] = 1
    for pb, r in ((54, range(17, 25)), (55, range(25, 36)), (56, range(36, 39)), (57, range(39, 52))):
        bb[pb] = 1 - sum(a[i] for i in r) % 2
    bb[58] = 1 if bst else 0
    return ["M"] + [f"{a[i]}{bb[i]}" for i in range(1, 60)]


def jjy_symbols(minute_utc: dt.datetime) -> list[str]:
    jst = (minute_utc + dt.timedelta(hours=9)).replace(tzinfo=None)
    b = {i: 0 for i in range(60)}
    _bcd_put(b, jst.minute, [(1, 40), (2, 20), (3, 10), (5, 8), (6, 4), (7, 2), (8, 1)])
    _bcd_put(b, jst.hour, [(12, 20), (13, 10), (15, 8), (16, 4), (17, 2), (18, 1)])
    _bcd_put(b, jst.timetuple().tm_yday, [(22, 200), (23, 100), (25, 80), (26, 40), (27, 20), (28, 10),
                                          (30, 8), (31, 4), (32, 2), (33, 1)])
    _bcd_put(b, jst.year % 100, [(41, 80), (42, 40), (43, 20), (44, 10), (45, 8), (46, 4), (47, 2), (48, 1)])
    _bcd_put(b, jst.isoweekday() % 7, [(50, 4), (51, 2), (52, 1)])
    b[36] = sum(b[i] for i in (12, 13, 15, 16, 17, 18)) % 2
    b[37] = sum(b[i] for i in (1, 2, 3, 5, 6, 7, 8)) % 2
    f = [str(b[i]) for i in range(60)]
    for m in (0, 9, 19, 29, 39, 49, 59):
        f[m] = "M"
    return f


def lf_time_audio(station: str, start: dt.datetime, seconds: int, fs: int = 12000, tone: float = 1000.0,
                  snr_db: float = 20.0, seed: int = 6) -> np.ndarray:
    """Synthetic DCF77 / MSF / JJY carrier keying as an audio tone."""
    rng = np.random.default_rng(seed)
    gen = {"dcf77": dcf77_symbols, "msf": msf_symbols, "jjy": jjy_symbols}[station]
    low = {"dcf77": 0.15, "msf": 0.005, "jjy": 0.1}[station]
    env = np.ones(seconds * fs)
    frames = {}
    for i, (t, s) in enumerate(_seconds(start, seconds)):
        key = t.replace(second=0)
        if key not in frames:
            frames[key] = gen(key)
        sym = frames[key][s]
        a = i * fs
        seg = lambda t0, t1: slice(a + int(t0 * fs), a + int(t1 * fs))   # noqa: E731
        if station == "dcf77":
            if sym != "M":
                env[seg(0, 0.1 if sym == "0" else 0.2)] = low
        elif station == "msf":
            if sym == "M":
                env[seg(0, 0.5)] = low
            else:
                env[seg(0, 0.1)] = low
                if sym[0] == "1":
                    env[seg(0.1, 0.2)] = low
                if sym[1] == "1":
                    env[seg(0.2, 0.3)] = low
        else:
            env[seg({"0": 0.8, "1": 0.5, "M": 0.2}[sym], 1.0)] = low
    n = np.arange(len(env))
    x = env * np.sin(2 * np.pi * tone * n / fs)
    noise = rng.normal(0, np.sqrt(0.5 / 10 ** (snr_db / 10)), len(x))
    return (0.3 * (x + noise)).astype(np.float32)


def _fsk(bits_per_sample_level, fs, center, shift, snr_db, bw, rng):
    """Continuous-phase FSK from a per-sample +1/-1 level array; SNR in `bw` Hz."""
    f = center + bits_per_sample_level * shift / 2
    x = np.sin(2 * np.pi * np.cumsum(f) / fs)
    sigma = np.sqrt(0.5 / 10 ** (snr_db / 10) * (fs / 2) / bw)
    return (0.1 * (x + rng.normal(0, sigma, len(x)))).astype(np.float32)


def rtty_audio(text: str, baud: float = 45.45, shift: float = 170.0, center: float = 1500.0,
               fs: int = 12000, snr_db: float = 10.0, reverse: bool = False, seed: int = 8) -> np.ndarray:
    """ITA2 RTTY, 1.5 stop bits; mark = upper tone unless reverse.  SNR in 500 Hz."""
    from .decoders.fsk import FIGS, ITA2_FIGS, ITA2_LTRS, LTRS
    rng = np.random.default_rng(seed)
    codes, figs = [LTRS, LTRS], False
    for ch in text.upper().replace("\n", "\r\n"):
        if ch in " \r\n":
            codes.append(ITA2_LTRS.index(ch))
            if ch == " ":
                figs = False                  # receiver unshifts on space (USOS)
        elif ch.isalpha():
            if figs:
                codes.append(LTRS)
                figs = False
            codes.append(ITA2_LTRS.index(ch))
        elif ch in ITA2_FIGS:
            if not figs:
                codes.append(FIGS)
                figs = True
            codes.append(ITA2_FIGS.index(ch))
    spb = fs / baud
    levels = [np.ones(int(fs * 1.0))]         # 1 s idle mark
    acc = 0.0
    for c in codes:
        bits = [0] + [(c >> k) & 1 for k in range(5)] + [1, 1]   # start, data, 1.5 stop (as 2 half-bits)
        durs = [1, 1, 1, 1, 1, 1, 1.5]
        for b, du in zip(bits[:6] + [1], durs):
            acc += du * spb
            n = int(acc)
            acc -= n
            levels.append(np.full(n, 1.0 if b else -1.0))
    levels.append(np.ones(int(fs * 1.0)))
    lv = np.concatenate(levels) * (-1 if reverse else 1)
    return _fsk(lv, fs, center, shift, snr_db, 500.0, rng)


def navtex_audio(message: str, center: float = 1000.0, fs: int = 12000, snr_db: float = 10.0,
                 phasing_s: float = 4.0, invert: bool = False, seed: int = 9) -> np.ndarray:
    """SITOR-B (CCIR 476) at 100 Bd, 170 Hz shift, DX/RX interleaved.  SNR in 500 Hz."""
    from .decoders.fsk import C476_ALPHA, C476_FIGS, C476_LTRS, C476_REP, CCIR476
    rng = np.random.default_rng(seed)
    ltr = {v[0]: k for k, v in CCIR476.items()}
    fig = {v[1]: k for k, v in CCIR476.items()}
    msg, figs = [C476_LTRS], False
    for ch in message.upper().replace("\n", "\r\n"):
        if ch in ltr and (not figs or ch in " \r\n"):
            msg.append(ltr[ch])
        elif ch in ltr:
            msg += [C476_LTRS, ltr[ch]]
            figs = False
        elif ch in fig:
            if not figs:
                msg.append(C476_FIGS)
                figs = True
            msg.append(fig[ch])
    nph = int(phasing_s * 100 / 14)
    stream = []
    for _ in range(nph):
        stream += [C476_REP, C476_ALPHA]
    for k in range(len(msg) + 3):
        stream.append(msg[k] if k < len(msg) else C476_ALPHA)
        stream.append(msg[k - 2] if 0 <= k - 2 < len(msg) else C476_ALPHA)
    for _ in range(nph):
        stream += [C476_REP, C476_ALPHA]
    bits = [(c >> (6 - i)) & 1 for c in stream for i in range(7)]
    spb = fs / 100.0
    lv = np.repeat(np.array(bits) * 2.0 - 1.0, int(spb))
    lv = np.concatenate((np.ones(fs), lv, np.ones(fs))) * (-1 if invert else 1)
    return _fsk(lv, fs, center, 170.0, snr_db, 500.0, rng)


def fax_test_chart(h: int = 240, w: int = 1810) -> np.ndarray:
    """Simple test chart (0..1): gradient band, checkerboard, diagonal lines, frame."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.ones((h, w)) * 0.95
    img[:30] = np.linspace(0, 1, w)[None, :]
    img[40:100] = ((x[40:100] // 60 + y[40:100] // 20) % 2).astype(float)
    img[110:] = np.where(np.abs(((x[110:] - 3 * y[110:]) % 200)) < 8, 0.0, 0.95)
    img[:, :6] = img[:, -6:] = 0.0
    img[-6:] = 0.0
    return img


def wefax_audio(image: np.ndarray, lpm: float = 120.0, ioc: int = 576, fs: int = 12000, ppm: float = 0.0,
                lead_s: float = 1.37, snr_db: float = 20.0, phasing_lines: int = 40, seed: int = 10) -> np.ndarray:
    """WMO radiofax: start tone, phasing, image, stop tone.  SNR in 2500 Hz."""
    rng = np.random.default_rng(seed)
    L = fs * 60.0 / lpm * (1 + ppm * 1e-6)
    w = image.shape[1]
    start_hz = 300.0 if ioc == 576 else 675.0
    parts = [np.zeros(int(lead_s * fs))]
    t = np.arange(int(5 * fs)) / fs
    parts.append((np.sin(2 * np.pi * start_hz * t) > 0).astype(float))
    phase_line = np.zeros(w)
    phase_line[:int(0.05 * w)] = 1.0
    rows = [phase_line] * phasing_lines + list(image)
    acc = 0.0
    for r in rows:
        acc += L
        n = int(acc)
        acc -= n
        parts.append(r[np.minimum((np.arange(n) * w / n).astype(int), w - 1)])
    parts.append((np.sin(2 * np.pi * 450.0 * t) > 0).astype(float))
    parts.append(np.zeros(int(5 * fs)))
    v = np.concatenate(parts)
    f = 1900.0 + 400.0 * (2 * v - 1)
    x = np.sin(2 * np.pi * np.cumsum(f) / fs)
    sigma = np.sqrt(0.5 / 10 ** (snr_db / 10) * (fs / 2) / 2500)
    return (0.1 * (x + rng.normal(0, sigma, len(x)))).astype(np.float32)


def ftx_audio(start: dt.datetime, seconds: int, messages, mode: str = "FT8", fs: int = 12000,
              seed: int = 11) -> np.ndarray:
    """FT8/FT4 cycles.  messages: list of (text, audio_hz, snr_db, dt) sent every cycle."""
    from .decoders import ft8 as F
    proto = F.PROTOCOLS[mode]
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, seconds * fs)
    t0 = start.timestamp()
    c = math.ceil(t0 / proto.cycle) * proto.cycle
    while c + proto.cycle <= t0 + seconds:
        i = int(round((c - t0) * fs))
        for text, f0, snr, dtt in messages:
            amp = np.sqrt(2 * 10 ** (snr / 10) * 2500 / (fs / 2))
            sig = F.synthesize(F.message_tones(text, proto), f0, proto, start=proto.t0 + dtt, amp=amp)
            x[i:i + len(sig)] += sig[:len(x) - i]
        c += proto.cycle
    return (0.05 * x).astype(np.float32)


def cw_keying(text: str, wpm: float = 20.0, fs: int = 12000, jitter: float = 0.0,
              lead: float = 2.0, rng=None) -> np.ndarray:
    """0..1 keying envelope with 4 ms raised-cosine edges."""
    from .decoders.cw import text_to_elements
    rng = rng or np.random.default_rng(4)
    unit = 1.2 / wpm
    key = [np.zeros(int(lead * fs))]
    for down, units in text_to_elements(text):
        n = int(max(0.3, units * (1 + jitter * rng.standard_normal())) * unit * fs)
        key.append(np.full(n, 1.0 if down else 0.0))
    key.append(np.zeros(int(lead * fs)))
    ramp = int(0.004 * fs)
    return np.convolve(np.concatenate(key), np.hanning(2 * ramp) / np.hanning(2 * ramp).sum(), "same")


def cw_audio(text: str, wpm: float = 20.0, pitch: float = 700.0, fs: int = 12000,
             snr_db: float = 10.0, jitter: float = 0.0, lead: float = 2.0, seed: int = 4) -> np.ndarray:
    """Morse audio.  SNR is measured in a 500 Hz bandwidth; `jitter` is the
    relative random timing error per element (e.g. 0.15 for hand-sent CW)."""
    rng = np.random.default_rng(seed)
    k = cw_keying(text, wpm, fs, jitter, lead, rng)
    n = np.arange(len(k))
    x = k * np.sin(2 * np.pi * pitch * n / fs)
    sigma = np.sqrt(0.5 / 10 ** (snr_db / 10) * (fs / 2) / 500)
    return (0.1 * (x + rng.normal(0, sigma, len(x)))).astype(np.float32)


def wspr_audio(start: dt.datetime, seconds: int, message: str = "K1ABC FN42 37", fs: int = 12000,
               snr_db: float = -20.0, f_center: float = 1500.0, seed: int = 3) -> np.ndarray:
    """WSPR transmissions in every even-minute cycle (SNR in 2500 Hz, WSJT convention)."""
    from .decoders import wspr_native as W
    call, grid, dbm = message.split()
    sym = W.encode(call, grid, int(dbm))
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, seconds * fs)                       # noise variance 1 over fs/2
    amp = np.sqrt(2 * 10 ** (snr_db / 10) * 2500 / (fs / 2))
    tx = W.synthesize(sym, f_center, fs, start=0.0, total=111, amp=amp)
    t0 = start.timestamp()
    c = (t0 // 120) * 120
    while c < t0 + seconds:
        i = int(round((c + 1.0 - t0) * fs))                 # transmissions start 1 s after even minute
        a, b = max(i, 0), min(i + len(tx), len(x))
        if b - a > 0.95 * len(tx):
            x[a:b] += tx[a - i:b - i]
        c += 120
    return (0.05 * x).astype(np.float32)


def wwv_audio(start: dt.datetime, seconds: int, fs: int = 12000, snr_db: float = 15.0,
              hole: bool = True, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    width = {"0": 0.17, "1": 0.47, "M": 0.77}
    n_all = seconds * fs
    sub = np.zeros(n_all)
    tick = np.zeros(n_all)
    tones = np.zeros(n_all)
    frames = {}
    for i, (t, s) in enumerate(_seconds(start, seconds)):
        key = t.replace(second=0)
        if key not in frames:
            frames[key] = wwv_symbols(key, hole=hole)
        sym = frames[key][s]
        a = i * fs + int(0.03 * fs)
        if sym is not None:
            sub[a:a + int(width[sym] * fs)] = 1.0
        if s not in (29, 59):
            tick[i * fs:i * fs + int(0.005 * fs)] = 1.0
        if 1 <= s < 45:
            tones[i * fs + int(0.04 * fs):(i + 1) * fs - int(0.01 * fs)] = 1.0
    n = np.arange(n_all)
    x = (0.5 * sub * np.sin(2 * np.pi * 100 * n / fs) + tick * np.sin(2 * np.pi * 1000 * n / fs)
         + 0.4 * tones * np.sin(2 * np.pi * 500 * n / fs))
    noise = rng.normal(0, np.sqrt(0.125 / 10 ** (snr_db / 10)), n_all)
    return (0.3 * (x + noise)).astype(np.float32)
