"""Built-in FT8 and FT4 encoder / decoder (no WSJT-X needed).

FT8: 15 s cycles, 79 x 8-GFSK symbols of 0.16 s (6.25 Hz spacing), three
     7x7 Costas sync arrays.  FT4: 7.5 s cycles, 105 x 4-GFSK symbols of
     48 ms (20.8 Hz spacing), four 4x4 Costas arrays, payload scrambled.
Both: 77-bit message + CRC-14 -> LDPC(174,91) -> Gray-coded symbols.

Decoding: symbol-length spectrogram (1/4-symbol time and 1/2-bin frequency
steps), Costas sync search, soft bits, belief-propagation LDPC decoding
with an ordered-statistics (OSD) fallback, CRC check, message unpacking
(standard / CQ / reports / RR73, free text, nonstandard + hashed calls).
The sparse parity-check matrix is derived at start-up from the published
generator matrix (and verified: every bit in exactly three checks).

Single pass, no signal subtraction: WSJT-X digs a few dB deeper on busy
bands.
"""
from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter

from .common import Decoder

FS = 12000

# ---------------------------------------------------------------------------------- LDPC

_GEN_HEX = """8329ce11bf31eaf509f27fc 761c264e25c259335493132 dc265902fb277c6410a1bdc 1b3f417858cd2dd33ec7f62
09fda4fee04195fd034783a 077cccc11b8873ed5c3d48a 29b62afe3ca036f4fe1a9da 6054faf5f35d96d3b0c8c3e
e20798e4310eed27884ae90 775c9c08e80e26ddae56318 b0b811028c2bf997213487c 18a0c9231fc60adf5c5ea32
76471e8302a0721e01b12b8 ffbccb80ca8341fafb47b2e 66a72a158f9325a2bf67170 c4243689fe85b1c51363a18
0dff739414d1a1b34b1c270 15b48830636c8b99894972e 29a89c0d3de81d665489b0e 4f126f37fa51cbe61bd6b94
99c47239d0d97d3c84e0940 1919b75119765621bb4f1e8 09db12d731faee0b86df6b8 488fc33df43fbdeea4eafb4
827423ee40b675f756eb5fe abe197c484cb74757144a9a 2b500e4bc0ec5a6d2bdbdd0 c474aa53d70218761669360
8eba1a13db3390bd6718cec 753844673a27782cc42012e 06ff83a145c37035a5c1268 3b37417858cc2dd33ec3f62
9a4a5a28ee17ca9c324842c bc29f465309c977e89610a4 2663ae6ddf8b5ce2bb29488 46f231efe457034c1814418
3fb2ce85abe9b0c72e06fbe de87481f282c153971a0a2e fcd7ccf23c69fa99bba1412 f0261447e9490ca8e474cec
4410115818196f95cdd7012 088fc31df4bfbde2a4eafb4 b8fef1b6307729fb0a078c0 5afea7acccb77bbc9d99a90
49a7016ac653f65ecdc9076 1944d085be4e7da8d6cc7d0 251f62adc4032f0ee714002 56471f8702a0721e00b12b8
2b8e4923f2dd51e2d537fa0 6b550a40a66f4755de95c26 a18ad28d4e27fe92a4f6c84 10c2e586388cb82a3d80758
ef34a41817ee02133db2eb0 7e9c0c54325a9c15836e000 3693e572d1fde4cdf079e86 bfb2cec5abe1b0c72e07fbe
7ee18230c583cccc57d4b08 a066cb2fedafc9f52664126 bb23725abc47cc5f4cc4cd2 ded9dba3bee40c59b5609b4
d9a7016ac653e6decdc9036 9ad46aed5f707f280ab5fc4 e5921c77822587316d7d3c2 4f14da8242a8b86dca73352
8b8b507ad467d4441df770e 22831c9cf1169467ad04b68 213b838fe2ae54c38ee7180 5d926b6dd71f085181a4e12
66ab79d4b29ee6e69509e56 958148682d748a38dd68baa b8ce020cf069c32a723ab14 f4331d6d461607e95752746
6da23ba424b9596133cf9c8 a636bcbc7b30c5fbeae67fe 5cb0d86a07df654a9089a20 f11f106848780fc9ecdd80a
1fbb5364fb8d2c9d730d5ba fcb86bc70a50c9d02a5d034 a534433029eac15f322e34c c989d9c7c3d3b8c55d75130
7bb38b2f0186d46643ae962 2644ebadeb44b9467d1f42c 608cc857594bfbb55d69600""".split()

_LDPC = {}


def _gf2_rref(M, cols):
    M = M.copy()
    r = 0
    piv = []
    for c in cols:
        nz = np.flatnonzero(M[r:, c])
        if not len(nz):
            continue
        p = r + nz[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        rows = np.flatnonzero(M[:, c])
        rows = rows[rows != r]
        M[rows] ^= M[r]
        piv.append(c)
        r += 1
        if r == M.shape[0]:
            break
    return M, piv


def ldpc():
    """Generator (parity part P), full generator G and sparse check matrix (Nm lists)."""
    if _LDPC:
        return _LDPC
    P = np.array([[int(b) for b in f"{int(h, 16):092b}"[:91]] for h in _GEN_HEX], np.uint8)
    Hs = np.concatenate([P, np.eye(83, dtype=np.uint8)], axis=1)
    rng = np.random.default_rng(12345)
    found = {}
    for _ in range(300):
        R, _p = _gf2_rref(Hs, rng.permutation(174))
        for row in R:
            if row.sum() <= 7:
                found[row.tobytes()] = row
        if len(found) >= 83:
            break
    H = np.array(sorted(found.values(), key=lambda r: tuple(np.flatnonzero(r))))
    if H.shape != (83, 174) or not np.all(H.sum(0) == 3):
        raise RuntimeError("LDPC parity-check derivation failed")
    Nm = np.full((83, 7), -1, np.int64)
    for i, row in enumerate(H):
        nz = np.flatnonzero(row)
        Nm[i, :len(nz)] = nz
    G = np.concatenate([np.eye(91, dtype=np.uint8), P.T], axis=1)       # codeword = a91 @ G
    _LDPC.update(P=P, G=G, H=H, Nm=Nm, mask=Nm >= 0)
    return _LDPC


def crc14(bits77) -> list[int]:
    reg = 0
    for b in list(bits77) + [0] * 5:
        reg ^= int(b) << 13
        reg = ((reg << 1) ^ 0x2757) & 0x3FFF if reg & 0x2000 else (reg << 1) & 0x3FFF
    return [(reg >> (13 - i)) & 1 for i in range(14)]


def ldpc_encode(a91) -> np.ndarray:
    a = np.asarray(a91, np.uint8)
    return np.concatenate([a, (ldpc()["P"].astype(np.int64) @ a) % 2]).astype(np.uint8)


def bp_decode(llr, max_iter=30):
    """Sum-product.  llr > 0 means bit = 1.  Returns hard bits or None."""
    L = ldpc()
    Nm, mask = L["Nm"], L["mask"]
    L0 = -np.asarray(llr, float)                       # internal: log P(0)/P(1)
    safe = np.where(mask, Nm, 0)
    flat_v = Nm[mask]
    m_vc = np.where(mask, L0[safe], 40.0)
    m_cv = np.zeros_like(m_vc)
    for _ in range(max_iter):
        t = np.tanh(np.clip(m_vc, -30, 30) / 2)
        t[~mask] = 1.0
        pre = np.cumprod(np.concatenate([np.ones((83, 1)), t[:, :-1]], axis=1), axis=1)
        suf = np.concatenate([np.cumprod(t[:, ::-1], axis=1)[:, ::-1][:, 1:], np.ones((83, 1))], axis=1)
        ext = np.clip(pre * suf, -0.999999, 0.999999)
        m_cv = np.where(mask, 2 * np.arctanh(ext), 0.0)
        tot = L0 + np.bincount(flat_v, weights=m_cv[mask], minlength=174)
        hard = (tot < 0).astype(np.uint8)
        if not np.any(np.where(mask, hard[safe], 0).sum(1) % 2):
            return hard
        m_vc = np.where(mask, tot[safe] - m_cv, 40.0)
    return None


def osd_decode(llr, order2=12):
    """Ordered-statistics decoding (order 1 + limited order 2).  Returns best codeword."""
    G = ldpc()["G"]
    rel = np.abs(llr)
    perm = np.argsort(-rel)
    Gp, piv = _gf2_rref(G[:, perm], range(174))
    hp = (np.asarray(llr)[perm] > 0).astype(np.uint8)
    relp = rel[perm]
    info = hp[piv]
    base = (info.astype(np.int64) @ Gp) % 2
    cands = [base[None, :]]
    order = np.argsort(relp[piv])                      # least reliable MRB rows first
    cands.append(base[None, :] ^ Gp)                   # order 1 (all rows)
    sub = order[:order2]
    i, j = np.triu_indices(len(sub), 1)
    cands.append(base[None, :] ^ Gp[sub[i]] ^ Gp[sub[j]])
    C = np.concatenate(cands).astype(np.uint8)
    metric = ((C != hp) * relp).sum(1)
    best = C[np.argmin(metric)]
    cw = np.zeros(174, np.uint8)
    cw[perm] = best
    return cw, float(metric.min() / (relp.sum() + 1e-12))


# ---------------------------------------------------------------------------------- protocols

COSTAS8 = [3, 1, 4, 0, 6, 5, 2]
GRAY8 = [0, 1, 3, 2, 5, 6, 4, 7]
FT4_COSTAS = [[0, 1, 3, 2], [1, 0, 2, 3], [2, 3, 1, 0], [3, 2, 0, 1]]
GRAY4 = [0, 1, 3, 2]
FT4_XOR = [int(b) for b in "".join(f"{x:08b}" for x in (0x4A, 0x5E, 0x89, 0xB4, 0xB0, 0x8A, 0x79, 0x55, 0xBE, 0x28))[:77]]


@dataclass(frozen=True)
class Proto:
    name: str
    nsps: int
    ntones: int
    nsym: int
    sync: tuple
    data: tuple
    gray: tuple
    bps: int
    cycle: float
    bt: float
    xor: tuple | None = None
    t0: float = 0.5

    @property
    def spacing(self):
        return FS / self.nsps


FT8 = Proto("FT8", 1920, 8, 79, ((0, tuple(COSTAS8)), (36, tuple(COSTAS8)), (72, tuple(COSTAS8))),
            tuple(list(range(7, 36)) + list(range(43, 72))), tuple(GRAY8), 3, 15.0, 2.0)
FT4 = Proto("FT4", 576, 4, 105, ((1, tuple(FT4_COSTAS[0])), (34, tuple(FT4_COSTAS[1])),
                                 (67, tuple(FT4_COSTAS[2])), (100, tuple(FT4_COSTAS[3]))),
            tuple(list(range(5, 34)) + list(range(38, 67)) + list(range(71, 100))), tuple(GRAY4), 2, 7.5, 1.0,
            tuple(FT4_XOR))
PROTOCOLS = {"FT8": FT8, "FT4": FT4}


# ---------------------------------------------------------------------------------- messages

A1 = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A3 = "0123456789"
A4 = " ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A38 = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/"
A42 = " 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+-./?"
NTOKENS, MAX22, MAXGRID4 = 2063592, 4194304, 32400


def _bits(v, n):
    return [(v >> (n - 1 - i)) & 1 for i in range(n)]


def _int(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def ihashcall(call: str, m: int) -> int | None:
    c = call.strip().upper().ljust(11)[:11]
    n = 0
    for ch in c:
        if ch not in A38:
            return None
        n = 38 * n + A38.index(ch)
    return ((47055833459 * n) % (1 << 64)) >> (64 - m)


class HashTable:
    def __init__(self):
        self.t = {10: {}, 12: {}, 22: {}}

    def add(self, call):
        if call and not call.startswith("<"):
            for m in self.t:
                h = ihashcall(call, m)
                if h is not None:
                    self.t[m][h] = call

    def get(self, h, m):
        c = self.t[m].get(h)
        return f"<{c}>" if c else "<...>"


def _std_call_6(call):
    c = call.upper()
    if len(c) >= 3 and c[2].isdigit():
        c6 = c
    elif len(c) >= 2 and c[1].isdigit():
        c6 = " " + c
    else:
        return None
    c6 = c6.ljust(6)
    if len(c6) != 6 or c6[0] not in A1 or c6[1] not in A2 or c6[2] not in A3 or any(ch not in A4 for ch in c6[3:]):
        return None
    return c6


def pack28(tok: str) -> int:
    t = tok.upper()
    if t == "DE":
        return 0
    if t == "QRZ":
        return 1
    if t == "CQ":
        return 2
    m = re.fullmatch(r"CQ (\d{3})", t)
    if m:
        return 3 + int(m.group(1))
    m = re.fullmatch(r"CQ ([A-Z]{1,4})", t)
    if m:
        s = m.group(1).rjust(4)
        v = 0
        for ch in s:
            v = 27 * v + A4.index(ch)
        return 1003 + v
    c6 = _std_call_6(t)
    if c6 is None:
        raise ValueError(f"not a standard callsign: {tok}")
    n = A1.index(c6[0])
    n = n * 36 + A2.index(c6[1])
    n = n * 10 + A3.index(c6[2])
    for ch in c6[3:]:
        n = n * 27 + A4.index(ch)
    return NTOKENS + MAX22 + n


def unpack28(n: int, hashes: HashTable) -> str | None:
    if n < NTOKENS:
        if n == 0:
            return "DE"
        if n == 1:
            return "QRZ"
        if n == 2:
            return "CQ"
        if n <= 1002:
            return f"CQ {n - 3:03d}"
        if n <= 532443:
            v = n - 1003
            s = ""
            for _ in range(4):
                s = A4[v % 27] + s
                v //= 27
            return "CQ " + s.strip()
        return None
    n -= NTOKENS
    if n < MAX22:
        return hashes.get(n, 22)
    n -= MAX22
    s = []
    for alpha, base in ((A4, 27), (A4, 27), (A4, 27), (A3, 10), (A2, 36)):
        s.append(alpha[n % base])
        n //= base
    if n >= 37:
        return None
    s.append(A1[n])
    call = "".join(reversed(s)).strip()
    if " " in call or not re.search(r"\d", call):
        return None
    return call


def pack77(text: str) -> list[int]:
    """Standard messages ('CQ K1ABC FN42', 'K1ABC W9XYZ -11', '... R-05', '... RR73') or free text."""
    w = text.upper().split()
    try:
        if len(w) >= 2:
            if w[0] == "CQ" and len(w) >= 3 and not re.fullmatch(r"[A-R]{2}\d{2}", w[2]) and len(w) <= 4:
                c1, rest = pack28(f"CQ {w[1]}"), w[2:]
            else:
                c1, rest = pack28(w[0]), w[1:]
            c2 = pack28(rest[0])
            tail = rest[1] if len(rest) > 1 else ""
            r = 0
            if tail == "R" and len(rest) > 2:
                r, tail = 1, rest[2]
            elif re.fullmatch(r"R[+-]\d{2}", tail):
                r, tail = 1, tail[1:]
            if tail == "":
                g = MAXGRID4 + 1
            elif tail in ("RRR", "RR73", "73"):
                g = MAXGRID4 + {"RRR": 2, "RR73": 3, "73": 4}[tail]
            elif re.fullmatch(r"[+-]\d{2}", tail):
                g = MAXGRID4 + 35 + int(tail)
            elif re.fullmatch(r"[A-R]{2}\d{2}", tail):
                g = ((ord(tail[0]) - 65) * 18 + ord(tail[1]) - 65) * 100 + int(tail[2]) * 10 + int(tail[3])
            else:
                raise ValueError
            if len(rest) > (3 if r and rest[1] == "R" else 2):
                raise ValueError
            return _bits(c1, 28) + [0] + _bits(c2, 28) + [0] + [r] + _bits(g, 15) + _bits(1, 3)
    except (ValueError, IndexError):
        pass
    t = text.upper()[:13].rjust(13)
    v = 0
    for ch in t:
        if ch not in A42:
            raise ValueError(f"cannot encode character {ch!r}")
        v = 42 * v + A42.index(ch)
    return _bits(v, 71) + _bits(0, 3) + _bits(0, 3)


def unpack77(b, hashes: HashTable) -> tuple[str | None, str]:
    """Returns (text, kind)."""
    i3 = _int(b[74:77])
    if i3 in (1, 2):
        c1, c2 = unpack28(_int(b[0:28]), hashes), unpack28(_int(b[29:57]), hashes)
        if c1 is None or c2 is None or c2.startswith("CQ") or c2 in ("DE", "QRZ"):
            return None, "bad"
        suf = "/R" if i3 == 1 else "/P"
        if b[28] and not c1.startswith(("CQ", "<")) and c1 not in ("DE", "QRZ"):
            c1 += suf
        if b[57] and not c2.startswith("<"):
            c2 += suf
        g = _int(b[59:74])
        r = b[58]
        if g < MAXGRID4:
            gs = f"{A4[1 + g // 1800]}{A4[1 + (g // 100) % 18]}{(g // 10) % 10}{g % 10}"
            tail = ("R " if r else "") + gs
        else:
            ir = g - MAXGRID4
            tail = {1: "", 2: "RRR", 3: "RR73", 4: "73"}.get(ir)
            if tail is None:
                tail = ("R" if r else "") + f"{ir - 35:+03d}"
        for c in (c1, c2):
            hashes.add(c.split("/")[0] if not c.startswith(("CQ", "<")) and c not in ("DE", "QRZ") else "")
        return f"{c1} {c2} {tail}".strip(), "std"
    if i3 == 0:
        n3 = _int(b[71:74])
        if n3 == 0:
            v = _int(b[0:71])
            s = ""
            for _ in range(13):
                s = A42[v % 42] + s
                v //= 42
            return (s.strip() or None), "free"
        if n3 == 5:
            return "TLM " + f"{_int(b[0:71]):018X}", "telemetry"
        return None, f"0.{n3}"
    if i3 == 4:
        v = _int(b[12:70])
        s = ""
        for _ in range(11):
            s = A38[v % 38] + s
            v //= 38
        call = s.strip()
        if not call:
            return None, "bad"
        hashes.add(call)
        if b[73]:
            return f"CQ {call}", "nonstd"
        h = hashes.get(_int(b[0:12]), 12)
        msg = f"{call} {h}" if b[70] else f"{h} {call}"
        r2 = _int(b[71:73])
        return msg + ("", " RRR", " RR73", " 73")[r2], "nonstd"
    return None, f"{i3}"


# ---------------------------------------------------------------------------------- encode / synth

def message_tones(text: str, proto: Proto = FT8) -> list[int]:
    m = pack77(text)
    if proto.xor:
        m = [x ^ y for x, y in zip(m, proto.xor)]
    cw = ldpc_encode(m + crc14(m))
    tones = [0] * proto.nsym
    for pos, pat in proto.sync:
        tones[pos:pos + len(pat)] = pat
    for i, s in enumerate(proto.data):
        v = _int(cw[i * proto.bps:(i + 1) * proto.bps])
        tones[s] = proto.gray[v]
    return tones


def synthesize(tones, f0: float, proto: Proto = FT8, fs: int = FS, start: float = 0.5,
               total: float | None = None, amp: float = 1.0) -> np.ndarray:
    """GFSK waveform; f0 = frequency of tone 0."""
    nsps = proto.nsps
    f = gaussian_filter1d(np.repeat(np.asarray(tones, float), nsps),
                          math.sqrt(math.log(2)) / (2 * math.pi * proto.bt) * nsps, mode="nearest")
    phase = 2 * np.pi * np.cumsum(f0 + f * proto.spacing) / fs
    x = np.sin(phase)
    ramp = nsps // 8
    w = np.ones(len(x))
    w[:ramp] = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
    w[-ramp:] = w[:ramp][::-1]
    total = total if total is not None else proto.cycle
    out = np.zeros(int(total * fs))
    i0 = int(start * fs)
    seg = (amp * x * w)[:max(0, len(out) - i0)]
    out[i0:i0 + len(seg)] = seg
    return out


# ---------------------------------------------------------------------------------- decode

def _spectrogram(audio, proto):
    nsps = proto.nsps
    step = nsps // 4
    n = (len(audio) - nsps) // step + 1
    if n <= 0:
        return None
    idx = np.arange(n)[:, None] * step + np.arange(nsps)
    return np.abs(np.fft.rfft(audio[idx], n=2 * nsps, axis=1)) ** 2


def _sync_score(E, proto):
    num = sum(E[pos + j, tone] for pos, pat in proto.sync for j, tone in enumerate(pat))
    den = sum(E[pos + j].sum() for pos, pat in proto.sync for j in range(len(pat)))
    return num / (den + 1e-30)


_REF = {}


def _ref_tables(proto):
    """Candidate-independent tables for the coherent sync search."""
    if proto.name not in _REF:
        nsps, sp = proto.nsps, proto.spacing
        rows = [(pos + j, tone, b) for b, (pos, pat) in enumerate(proto.sync) for j, tone in enumerate(pat)]
        dfr = np.arange(-8, 9) / 16.0                                         # +-1/2 tone in 1/16 steps
        sym = np.array([r[0] for r in rows])
        tone = np.array([r[1] for r in rows])
        n = np.arange(nsps)
        W = np.exp(-2j * np.pi * (dfr[:, None, None] + tone[None, :, None]) * sp * n[None, None, :] / FS)
        _REF[proto.name] = (sym, np.array([r[2] for r in rows]), dfr, W)
    return _REF[proto.name]


def _refine(audio, proto, t_samp, f0):
    """Fine timing/frequency by coherent correlation with the Costas arrays, then
    complex symbol spectra.  Returns (score, E, cs, t, f); cs is phase-referenced to
    absolute time so a continuous-phase signal adds up coherently across symbols."""
    nsps, sp = proto.nsps, proto.spacing
    sym, blk, dfr, W = _ref_tables(proto)
    n = np.arange(nsps)
    base = np.exp(-2j * np.pi * f0 * n / FS)
    nblk = len(proto.sync)
    best = (-1.0, t_samp, f0)
    for dts in np.arange(-nsps // 8, nsps // 8 + 1, nsps // 32):
        t = int(t_samp + dts)
        if t < 0 or t + proto.nsym * nsps > len(audio):
            continue
        Xs = audio[t + sym[:, None] * nsps + n[None, :]] * base                  # (nsync, nsps)
        c = np.einsum("rn,frn->fr", Xs, W)                                        # (nf, nsync)
        f_all = f0 + dfr * sp
        c *= np.exp(-2j * np.pi * f_all[:, None] * nsps / FS * sym[None, :])     # absolute phase
        metric = sum(np.abs(c[:, blk == b].sum(1)) ** 2 for b in range(nblk))
        k = int(np.argmax(metric))
        if metric[k] > best[0]:
            best = (float(metric[k]), t, float(f_all[k]))
    _m, t, f = best
    if t < 0 or t + proto.nsym * nsps > len(audio):
        return (-1.0, None, None, t, f)
    X = audio[t:t + proto.nsym * nsps].reshape(proto.nsym, nsps)
    cs = X @ np.exp(-2j * np.pi * np.outer(n, f + sp * np.arange(proto.ntones)) / FS)
    cs *= np.exp(-2j * np.pi * f * nsps / FS * np.arange(proto.nsym))[:, None]
    E = np.abs(cs) ** 2
    return (_sync_score(E, proto), E, cs, t, f)


_COMBO = {}


def _combos(M, m, bps, gray):
    key = (M, m)
    if key not in _COMBO:
        digits = np.array(np.unravel_index(np.arange(M ** m), (M,) * m)).T          # (M^m, m), MSB first
        tones = np.asarray(gray)[digits]
        bits = (digits[:, :, None] >> (bps - 1 - np.arange(bps))) & 1             # (M^m, m, bps)
        _COMBO[key] = (tones, bits.astype(bool))
    return _COMBO[key]


def _runs(seq):
    runs, cur = [], [seq[0]]
    for s in seq[1:]:
        if s == cur[-1] + 1:
            cur.append(s)
        else:
            runs.append(cur)
            cur = [s]
    return runs + [cur]


def _llr_coherent(cs, proto, nsym):
    """Bit metrics from coherent sums over groups of `nsym` consecutive data symbols
    (max-log over all tone sequences), normalised as in WSJT-X."""
    M, bps = proto.ntones, proto.bps
    pos = {s: i for i, s in enumerate(proto.data)}
    bm = np.zeros(len(proto.data) * bps)
    for run in _runs(list(proto.data)):
        for g in range(0, len(run), nsym):
            idx = run[g:g + nsym]
            tones, bits = _combos(M, len(idx), bps, proto.gray)
            s2 = np.abs(sum(cs[idx[i], tones[:, i]] for i in range(len(idx))))
            for i, s in enumerate(idx):
                for b in range(bps):
                    msk = bits[:, i, b]
                    bm[pos[s] * bps + b] = s2[msk].max() - s2[~msk].max()
    return 2.83 * bm / (np.std(bm) + 1e-12)


def _llr(E, proto, noise=None):
    """Bit LLRs from symbol energies using the exact non-coherent FSK likelihood
    log I0(2*sqrt(Es*E_k)/N0), with signal and noise levels estimated from the
    symbols themselves (noise: the non-signal tones; signal: the strongest tone)."""
    from scipy.special import i0e
    D = E[list(proto.data)]
    srt = np.sort(E, axis=1)
    n0 = noise if noise is not None else max(float(np.mean(srt[:, :-1])), 1e-30)
    es = max(float(np.mean(srt[:, -1])) - n0, 0.05 * n0)
    x = 2 * np.sqrt(es * D) / n0
    ll = np.log(i0e(x)) + x                           # log I0(x), overflow-safe
    llr = np.zeros(len(proto.data) * proto.bps)
    gray = np.array(proto.gray)
    for bit in range(proto.bps):
        ones = gray[[v for v in range(proto.ntones) if (v >> (proto.bps - 1 - bit)) & 1]]
        zeros = gray[[v for v in range(proto.ntones) if not (v >> (proto.bps - 1 - bit)) & 1]]
        llr[bit::proto.bps] = np.logaddexp.reduce(ll[:, ones], 1) - np.logaddexp.reduce(ll[:, zeros], 1)
    return np.clip(llr, -25, 25)


def decode(audio: np.ndarray, proto: Proto = FT8, dial_hz: float = 0.0, fmin: float = 200.0,
           fmax: float = 3000.0, max_cand: int = 120, hashes: HashTable | None = None,
           osd_cand: int = 40) -> list[dict]:
    """Decode one cycle of 12 kS/s audio starting at the cycle boundary."""
    hashes = hashes if hashes is not None else HashTable()
    audio = np.asarray(audio, np.float64)
    P = _spectrogram(audio, proto)
    if P is None:
        return []
    nt, nf = P.shape
    span = 4 * (proto.nsym - 1)
    nt0 = nt - span
    df = FS / (2 * proto.nsps)
    b_lo = max(0, int(fmin / df))
    b_hi = min(nf - 2 * (proto.ntones - 1) - 1, int(fmax / df))
    if nt0 <= 0 or b_hi <= b_lo:
        return []
    bvec = np.arange(b_lo, b_hi)
    num = np.zeros((nt0, len(bvec)))
    den = np.zeros((nt0, len(bvec)))
    for pos, pat in proto.sync:
        for j, tone in enumerate(pat):
            rows = P[4 * (pos + j):4 * (pos + j) + nt0]
            num += rows[:, bvec + 2 * tone]
            den += sum(rows[:, bvec + 2 * k] for k in range(proto.ntones))
    score = num / (den + 1e-30)
    thresh = 1.5 / proto.ntones
    peaks = (score == maximum_filter(score, size=(3, 5))) & (score > thresh)
    ti, fi = np.nonzero(peaks)
    order = np.argsort(-score[ti, fi])[:max_cand]
    noise = np.median(P[:, b_lo:b_hi + 2 * proto.ntones])
    snr_off = 10 * np.log10(2500.0 / proto.spacing)
    results, seen = [], set()
    nref = 0
    for rank, k in enumerate(order):
        t0, b0 = int(ti[k]), int(bvec[fi[k]])
        if any(abs(b0 * df - r["audio_hz"]) < proto.spacing * 1.5 and abs(t0 * proto.nsps / 4 / FS - proto.t0 - r["dt"]) < 0.2
               for r in results):
            continue                                  # neighbour of a signal already decoded
        E = P[t0 + 4 * np.arange(proto.nsym)][:, b0 + 2 * np.arange(proto.ntones)]
        cw, via, f_hz, t_s = bp_decode(_llr(E, proto)), "bp", b0 * df, t0 * proto.nsps / 4 / FS
        if cw is None and nref < osd_cand:            # refine, coherent multi-symbol metrics, BP, OSD
            nref += 1
            _s, E, cs, t_samp, f_hz = _refine(audio, proto, t0 * proto.nsps // 4, b0 * df)
            if E is None:
                continue
            t_s = t_samp / FS
            llrs = [_llr_coherent(cs, proto, m) for m in ((4, 3, 2) if proto.ntones == 8 else (6, 4, 3, 2))]
            llrs.append(np.mean(llrs, axis=0))
            for i, llr in enumerate(llrs):
                cw = bp_decode(llr)
                if cw is not None:
                    via = f"bp{i + 2}"
                    break
            if cw is None:
                cw, dist = osd_decode(llrs[0])
                via = "osd"
                if dist > 0.15:
                    continue
        if cw is None:
            continue
        a91 = [int(x) for x in cw[:91]]
        if not any(a91[:77]) or crc14(a91[:77]) != a91[77:91]:
            continue
        m = a91[:77]
        if proto.xor:
            m = [x ^ y for x, y in zip(m, proto.xor)]
        text, kind = unpack77(m, hashes)
        if text is None or (via == "osd" and kind not in ("std", "free", "nonstd")):
            continue
        if text in seen:
            continue
        seen.add(text)
        sync_pow = np.mean([E[pos + j, tone] for pos, pat in proto.sync for j, tone in enumerate(pat)])
        snr = 10 * np.log10(max(sync_pow / noise - 1, 1e-3)) - snr_off
        results.append(dict(snr=int(round(snr)), dt=round(t_s - proto.t0, 1),
                            audio_hz=round(f_hz), freq_mhz=(dial_hz + f_hz) / 1e6, message=text,
                            mode=proto.name, decoder=via, kind=kind))
    return sorted(results, key=lambda r: r["audio_hz"])


class FTxDecoder(Decoder):
    """Buffers audio and decodes every FT8 (15 s) or FT4 (7.5 s) cycle in a thread."""

    def __init__(self, emit, dial_getter, fs: float = 12000.0, mode: str = "FT8"):
        super().__init__(emit, fs)
        self.proto = PROTOCOLS[mode]
        self.name = mode
        self.dial_getter = dial_getter
        self.hashes = HashTable()
        self.buf = np.zeros(0, np.float32)
        self.buf_t0 = None
        self.done: set[float] = set()
        self.threads: list[threading.Thread] = []
        self.busy = threading.Lock()
        ldpc()
        emit("status", f"{mode} decoder ready; waiting for the next cycle")

    def feed(self, x, t_end):
        if not len(x):
            return
        t_start = t_end - len(x) / self.fs
        if self.buf_t0 is None or abs(t_start - (self.buf_t0 + len(self.buf) / self.fs)) > 0.5:
            self.buf, self.buf_t0 = np.zeros(0, np.float32), t_start
        self.buf = np.concatenate((self.buf, x.astype(np.float32)))
        cyc = self.proto.cycle
        maxlen = int(self.fs * 3 * cyc)
        if len(self.buf) > maxlen:
            cut = len(self.buf) - maxlen
            self.buf = self.buf[cut:]
            self.buf_t0 += cut / self.fs
        self._check(final=False)

    def flush(self):
        self._check(final=True)

    def _check(self, final):
        if self.buf_t0 is None:
            return
        cyc = self.proto.cycle
        now = self.buf_t0 + len(self.buf) / self.fs
        need = (cyc - 1.5) if final else cyc
        t0 = math.floor((now - need) / cyc) * cyc
        if t0 in self.done or self.buf_t0 > t0 + 0.8:
            return
        self.done.add(t0)
        i0 = int(round((t0 - self.buf_t0) * self.fs))
        n = int(cyc * self.fs)
        seg = np.zeros(n, np.float32)
        a, b = max(i0, 0), min(i0 + n, len(self.buf))
        if b > a:
            seg[a - i0:b - i0] = self.buf[a:b]
        th = threading.Thread(target=self._run, args=(t0, seg, float(self.dial_getter())), daemon=True)
        th.start()
        self.threads = [t for t in self.threads if t.is_alive()] + [th]

    def _run(self, t0, seg, dial):
        with self.busy:
            t = time.time()
            try:
                res = decode(seg, self.proto, dial, hashes=self.hashes)
            except Exception as e:
                self.emit("status", f"decode failed: {e}")
                return
            hhmmss = time.strftime("%H%M%S", time.gmtime(t0))
            for r in res:
                r.update(utc=hhmmss, drift=0)
                self.emit("spot", r)
            self.emit("status", f"{time.strftime('%H:%M:%S', time.gmtime(t0))} {len(res)} decode(s) "
                                f"[{time.time() - t:.1f} s]")

    def join(self, timeout: float = 60.0):
        for th in self.threads:
            th.join(timeout)
