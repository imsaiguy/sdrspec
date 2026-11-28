"""Signal sources.

Every source calls ``sink(block, t_wall_end)`` from its own thread, where
``block`` is a 1-D numpy array (complex64 for I/Q, float32 for audio) and
``t_wall_end`` is the UNIX time of the last sample.  ``sink(None, t)`` marks
end of stream.
"""
from __future__ import annotations

import calendar
import collections
import ctypes
import glob
import os
import re
import shutil
import threading
import time
from ctypes import POINTER, byref, c_float, c_int, c_uint8, c_uint32, c_uint64, c_void_p

import numpy as np


class Source:
    name = "source"
    is_complex = False
    fs = 48000.0
    center_hz = 0.0
    lossless = False          # True: engine must never drop blocks (file playback)
    hardware_tuning = False   # True: set_center retunes a real radio

    def start(self, sink):
        raise NotImplementedError

    def stop(self):
        pass

    def set_center(self, hz: float):
        self.center_hz = float(hz)

    def describe(self) -> str:
        return f"{self.name}  {self.fs / 1e3:g} kS/s"


# --------------------------------------------------------------------------------------
# Airspy HF+ / HF+ Discovery via airspyhf.dll (ships with SDR#)
# --------------------------------------------------------------------------------------

class _Transfer(ctypes.Structure):
    _fields_ = [("device", c_void_p), ("ctx", c_void_p), ("samples", POINTER(c_float)),
                ("sample_count", c_int), ("dropped_samples", c_uint64)]


_CB = ctypes.CFUNCTYPE(c_int, POINTER(_Transfer))


_MACHINES = {0x8664: "64-bit (x64)", 0x14C: "32-bit (x86)", 0xAA64: "ARM64"}


def dll_machine(path: str) -> str:
    """CPU architecture a DLL was built for, read from its PE header."""
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
        pe = int.from_bytes(head[0x3C:0x40], "little")
        if head[:2] != b"MZ" or head[pe:pe + 4] != b"PE\0\0":
            return "not a DLL"
        return _MACHINES.get(int.from_bytes(head[pe + 4:pe + 6], "little"), "unknown")
    except OSError:
        return "unreadable"


def dll_imports(path: str) -> list[str]:
    """Names of the DLLs that `path` imports (from its PE import table)."""
    import struct
    try:
        b = open(path, "rb").read()
        pe = struct.unpack_from("<I", b, 0x3C)[0]
        nsec, optsz = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
        opt = pe + 24
        dd = opt + (112 if struct.unpack_from("<H", b, opt)[0] == 0x20B else 96)
        imp_rva = struct.unpack_from("<I", b, dd + 8)[0]
        secs = [struct.unpack_from("<IIII", b, opt + optsz + 40 * i + 8) for i in range(nsec)]

        def off(rva):
            for vsize, va, rsize, raw in secs:
                if va <= rva < va + max(vsize, rsize):
                    return rva - va + raw
            raise ValueError(rva)
        names, p = [], off(imp_rva)
        while struct.unpack_from("<I", b, p + 12)[0]:
            o = off(struct.unpack_from("<I", b, p + 12)[0])
            names.append(b[o:b.index(b"\0", o)].decode())
            p += 20
        return names
    except Exception:
        return []


def missing_dependencies(path: str) -> list[str]:
    """DLLs needed by `path` (and by its companions in the same folder) that cannot be found."""
    import sys
    folder = os.path.dirname(os.path.abspath(path))
    dirs = [folder, os.path.dirname(sys.executable), getattr(sys, "base_prefix", ""),
            os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")]
    dirs += os.environ.get("PATH", "").split(os.pathsep)
    missing, seen, todo = [], set(), [path]
    while todo:
        for name in dll_imports(todo.pop()):
            key = name.lower()
            if key in seen or key.startswith(("api-ms-", "ext-ms-")):
                continue
            seen.add(key)
            hit = next((os.path.join(d, name) for d in dirs if d and os.path.isfile(os.path.join(d, name))), None)
            if hit is None:
                missing.append(name)
            elif os.path.dirname(os.path.abspath(hit)) == folder:
                todo.append(hit)                    # check what the companion DLL needs, too
    return missing


def python_machine() -> str:
    import platform
    import struct
    if struct.calcsize("P") == 4:
        return "32-bit (x86)"
    return "ARM64" if platform.machine().upper() in ("ARM64", "AARCH64") else "64-bit (x64)"


def find_airspyhf_dll(user_path: str | None = None, any_arch: bool = False) -> str | None:
    """First airspyhf.dll found whose architecture matches this Python (any_arch: first at all)."""
    cands = []
    if user_path:
        cands.append(user_path)
    if os.environ.get("AIRSPYHF_DLL"):
        cands.append(os.environ["AIRSPYHF_DLL"])
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.path.join(here, "airspyhf.dll"), os.path.join(os.path.dirname(here), "airspyhf.dll")]
    bases = [os.environ.get("ProgramFiles", r"C:\Program Files"),
             os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
             "C:\\", os.path.expanduser("~"), os.path.expanduser(r"~\Desktop"),
             os.path.expanduser(r"~\Downloads"), os.path.expanduser(r"~\Documents")]
    for b in bases:
        cands += glob.glob(os.path.join(b, "*sdr*", "airspyhf.dll"))
        cands += glob.glob(os.path.join(b, "*airspy*", "airspyhf.dll"))
    w = shutil.which("airspyhf.dll") or shutil.which("airspyhf")
    if w:
        cands.append(w)
    want = python_machine()
    for c in cands:
        if c and os.path.isfile(c) and (any_arch or dll_machine(c) == want):
            return c
    return None


class AirspyHFSource(Source):
    name = "Airspy HF+"
    is_complex = True
    hardware_tuning = True
    DEFAULT_RATES = [912000, 768000, 456000, 384000, 256000, 192000]

    def __init__(self, center_hz: float, fs: float = 768000, dll_path: str | None = None,
                 hf_agc: bool = True, agc_high: bool = False, att_db: int = 0, lna: bool = False):
        want = python_machine()
        if dll_path and os.path.isfile(dll_path) and dll_machine(dll_path) != want:
            raise RuntimeError(f"{dll_path} is a {dll_machine(dll_path)} DLL, but Python here is {want}.\n"
                               f"Use the airspyhf.dll from a 64-bit SDR# (the 'sdrsharp-x64' download).")
        path = find_airspyhf_dll(dll_path)
        if not path:
            other = find_airspyhf_dll(dll_path, any_arch=True)
            if other:
                raise RuntimeError(f"Only found {other}, which is {dll_machine(other)}; Python here is {want}.\n"
                                   f"Copy airspyhf.dll, libusb-1.0.dll and pthreadVC2.dll from a 64-bit "
                                   f"SDR# (the 'sdrsharp-x64' download) into the sdrspec folder.")
            raise RuntimeError("airspyhf.dll not found. Copy airspyhf.dll, libusb-1.0.dll and pthreadVC2.dll "
                               "from a 64-bit SDR# folder into the sdrspec folder, or set the 'DLL' field.")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(os.path.abspath(path)))
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            folder = os.path.dirname(os.path.abspath(path))
            missing = missing_dependencies(path)
            wrong = [f for f in os.listdir(folder) if f.lower().endswith(".dll")
                     and f.lower() in {n.lower() for n in dll_imports(path)}
                     and dll_machine(os.path.join(folder, f)) != want]
            if missing:
                hint = (f"\n\nMissing: {', '.join(missing)}\nCopy {'it' if len(missing) == 1 else 'them'} "
                        f"from the same 64-bit SDR# folder into\n{folder}")
            elif wrong:
                hint = f"\n\nWrong type (must be {want}): {', '.join(wrong)}"
            else:
                hint = ""
            raise RuntimeError(f"Could not load {path}:\n{e}{hint}") from e
        lib.airspyhf_open.argtypes = [POINTER(c_void_p)]
        for fn, extra in (("airspyhf_close", []), ("airspyhf_stop", []),
                          ("airspyhf_set_samplerate", [c_uint32]), ("airspyhf_set_freq", [c_uint32]),
                          ("airspyhf_get_samplerates", [POINTER(c_uint32), c_uint32]),
                          ("airspyhf_start", [_CB, c_void_p])):
            getattr(lib, fn).argtypes = [c_void_p] + extra
            getattr(lib, fn).restype = c_int
        lib.airspyhf_open.restype = c_int
        for fn in ("airspyhf_set_hf_agc", "airspyhf_set_hf_agc_threshold",
                   "airspyhf_set_hf_att", "airspyhf_set_hf_lna"):
            if hasattr(lib, fn):
                getattr(lib, fn).argtypes = [c_void_p, c_uint8]
                getattr(lib, fn).restype = c_int
        dev = c_void_p()
        if lib.airspyhf_open(byref(dev)) != 0 or not dev.value:
            raise RuntimeError("Could not open the Airspy HF+ (not plugged in, or SDR# is using it? "
                               "Close SDR# first - only one program can own the radio).")
        self.lib, self.dev, self.dll_path = lib, dev, path
        self.rates = self._query_rates() or self.DEFAULT_RATES
        fs = min(self.rates, key=lambda r: abs(r - fs))
        if lib.airspyhf_set_samplerate(dev, int(fs)) != 0:
            raise RuntimeError(f"airspyhf_set_samplerate({fs}) failed")
        self.fs = float(fs)
        self.dropped = 0
        self.set_center(center_hz)
        self.set_gain(hf_agc, agc_high, att_db, lna)

    def _query_rates(self) -> list[int]:
        n = c_uint32(0)
        if self.lib.airspyhf_get_samplerates(self.dev, byref(n), 0) != 0 or n.value == 0:
            return []
        arr = (c_uint32 * n.value)()
        self.lib.airspyhf_get_samplerates(self.dev, arr, n.value)
        return sorted({int(v) for v in arr if v}, reverse=True)

    def set_center(self, hz: float):
        self.center_hz = float(hz)
        if self.dev:
            self.lib.airspyhf_set_freq(self.dev, int(round(hz)))

    def set_gain(self, hf_agc=True, agc_high=False, att_db=0, lna=False):
        L, d = self.lib, self.dev
        if hasattr(L, "airspyhf_set_hf_agc"):
            L.airspyhf_set_hf_agc(d, 1 if hf_agc else 0)
        if hasattr(L, "airspyhf_set_hf_agc_threshold"):
            L.airspyhf_set_hf_agc_threshold(d, 1 if agc_high else 0)
        if hasattr(L, "airspyhf_set_hf_att") and not hf_agc:
            L.airspyhf_set_hf_att(d, max(0, min(8, int(att_db) // 6)))
        if hasattr(L, "airspyhf_set_hf_lna"):
            L.airspyhf_set_hf_lna(d, 1 if lna else 0)

    def start(self, sink):
        def on_samples(tp):
            try:
                t = tp.contents
                a = np.ctypeslib.as_array(t.samples, shape=(2 * t.sample_count,))
                if t.dropped_samples:
                    self.dropped += int(t.dropped_samples)
                sink(a.view(np.complex64).copy(), time.time())
            except Exception:   # never let an exception escape into C
                pass
            return 0
        self._cb = _CB(on_samples)
        if self.lib.airspyhf_start(self.dev, self._cb, None) != 0:
            raise RuntimeError("airspyhf_start failed")

    def stop(self):
        if self.dev:
            try:
                self.lib.airspyhf_stop(self.dev)
            finally:
                self.lib.airspyhf_close(self.dev)
                self.dev = None

    def describe(self):
        return f"Airspy HF+  {self.fs / 1e3:g} kS/s  dropped={self.dropped}"


# --------------------------------------------------------------------------------------
# SoapySDR (any device with a Soapy module, e.g. driver=airspyhf, driver=airspy, rtlsdr)
# --------------------------------------------------------------------------------------

class SoapySource(Source):
    name = "SoapySDR"
    is_complex = True
    hardware_tuning = True

    def __init__(self, args: str, center_hz: float, fs: float, gain: float | None = None,
                 hw_bw: float | None = None):
        try:
            import SoapySDR
            from SoapySDR import SOAPY_SDR_CF32, SOAPY_SDR_RX
        except ImportError as e:
            raise RuntimeError("SoapySDR Python bindings not installed (install PothosSDR or "
                               "radioconda and use that Python).") from e
        self._S, self._RX, self._CF32 = SoapySDR, SOAPY_SDR_RX, SOAPY_SDR_CF32
        self.dev = SoapySDR.Device(args)
        self.dev.setSampleRate(SOAPY_SDR_RX, 0, float(fs))
        self.fs = float(self.dev.getSampleRate(SOAPY_SDR_RX, 0))
        if hw_bw:
            try:
                self.dev.setBandwidth(SOAPY_SDR_RX, 0, float(hw_bw))
            except Exception:
                pass
        if gain is not None:
            self.dev.setGainMode(SOAPY_SDR_RX, 0, False)
            self.dev.setGain(SOAPY_SDR_RX, 0, float(gain))
        self.set_center(center_hz)
        self.name = f"SoapySDR({args})"
        self._run = False

    def set_center(self, hz):
        self.center_hz = float(hz)
        self.dev.setFrequency(self._RX, 0, float(hz))

    def start(self, sink):
        self.stream = self.dev.setupStream(self._RX, self._CF32)
        self.dev.activateStream(self.stream)
        self._run = True

        def loop():
            mtu = max(4096, int(self.fs * 0.01))
            buf = np.empty(mtu, np.complex64)
            while self._run:
                sr = self.dev.readStream(self.stream, [buf], mtu, timeoutUs=200000)
                if sr.ret > 0:
                    sink(buf[:sr.ret].copy(), time.time())
        self._th = threading.Thread(target=loop, daemon=True)
        self._th.start()

    def stop(self):
        self._run = False
        if getattr(self, "_th", None):
            self._th.join(1.0)
        try:
            self.dev.deactivateStream(self.stream)
            self.dev.closeStream(self.stream)
        except Exception:
            pass


# --------------------------------------------------------------------------------------
# Sound-card input (SDR# audio via VB-Audio Cable, or a stereo I/Q sound card)
# --------------------------------------------------------------------------------------

def list_audio_devices(kind: str = "input") -> list[tuple[int, str]]:
    try:
        import sounddevice as sd
    except ImportError:
        return []
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d[key] > 0:
            out.append((i, f"{d['name']}  [{apis[d['hostapi']]['name']}]"))
    return out


class AudioSource(Source):
    name = "Audio input"

    def __init__(self, device=None, fs: float = 48000, iq: bool = False, swap_iq: bool = False,
                 center_hz: float = 0.0):
        import sounddevice  # noqa: F401  (fail early if missing)
        self.device, self.fs, self.is_complex, self.swap = device, float(fs), iq, swap_iq
        self.center_hz = center_hz
        self.overflows = 0
        self.name = "Audio I/Q input" if iq else "Audio input"

    def start(self, sink):
        import sounddevice as sd

        def cb(indata, frames, t, status):
            if status:
                self.overflows += 1
            if self.is_complex:
                i, q = (indata[:, 1], indata[:, 0]) if self.swap else (indata[:, 0], indata[:, 1])
                x = (i + 1j * q).astype(np.complex64)
            else:
                x = indata[:, 0].copy()
            sink(x, time.time())
        self.stream = sd.InputStream(device=self.device, channels=2 if self.is_complex else 1,
                                     samplerate=self.fs, dtype="float32",
                                     blocksize=int(self.fs * 0.05), callback=cb)
        self.stream.start()

    def stop(self):
        if getattr(self, "stream", None):
            self.stream.stop()
            self.stream.close()

    def describe(self):
        return f"{self.name}  {self.fs / 1e3:g} kS/s  overflows={self.overflows}"


class AudioOutput:
    """Speaker output fed from the processing thread through a small FIFO."""

    def __init__(self, fs: float, device=None, max_latency: float = 0.5, cushion: float = 0.15,
                 channels: int = 1):
        import sounddevice as sd
        self.channels = channels                 # 1: write() takes (n,), 2: write() takes (n, 2)
        self.q = collections.deque()
        self.lock = threading.Lock()
        self.n = 0
        self.max_n = int(fs * max_latency)
        # play only once `cushion` seconds are queued (again after any underrun), so a late
        # block from the processing thread (e.g. while the GUI repaints) doesn't cause a gap
        self.cushion_n = int(fs * cushion)
        self.playing = False
        self.underruns = 0
        self.stream = sd.OutputStream(samplerate=fs, channels=channels, dtype="float32",
                                      device=device, callback=self._cb)
        self.stream.start()

    def write(self, x: np.ndarray):
        with self.lock:
            self.q.append(x.astype(np.float32, copy=False))
            self.n += len(x)
            while self.n > self.max_n and self.q:
                self.n -= len(self.q.popleft())

    def _cb(self, outdata, frames, t, status):
        out = outdata if self.channels > 1 else outdata[:, 0]
        filled = 0
        with self.lock:
            if not self.playing:
                if self.n < self.cushion_n:
                    out[:] = 0.0
                    return
                self.playing = True
            while filled < frames and self.q:
                a = self.q[0]
                take = min(frames - filled, len(a))
                out[filled:filled + take] = a[:take]
                filled += take
                if take == len(a):
                    self.q.popleft()
                else:
                    self.q[0] = a[take:]
            self.n -= filled
            if filled < frames:              # ran dry: rebuild the cushion before playing on
                self.playing = False
                self.underruns += 1
        out[filled:] = 0.0

    def close(self):
        self.stream.stop()
        self.stream.close()


# --------------------------------------------------------------------------------------
# WAV file (mono audio, or stereo I/Q e.g. an SDR# baseband recording)
# --------------------------------------------------------------------------------------

def _parse_sdrsharp_name(path: str):
    """SDR# names recordings like SDRSharp_20240101_123456Z_10000000Hz_IQ.wav."""
    base = os.path.basename(path)
    m = re.search(r"_(\d+)Hz", base)
    center = float(m.group(1)) if m else None
    m = re.search(r"(\d{8})_(\d{6})Z", base)
    t0 = None
    if m:
        try:
            t0 = calendar.timegm(time.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"))
        except ValueError:
            pass
    return center, t0


class WavFileSource(Source):
    lossless = True

    def __init__(self, path: str, center_hz: float | None = None, realtime: bool = True,
                 loop: bool = False, swap_iq: bool = False, start_time: float | None = None):
        from scipy.io import wavfile
        fs, data = wavfile.read(path, mmap=True)
        self.path, self.fs, self.data = path, float(fs), data
        self.is_complex = data.ndim == 2 and data.shape[1] >= 2
        c, t0 = _parse_sdrsharp_name(path)
        self.center_hz = center_hz if center_hz is not None else (c or 0.0)
        self.file_t0 = start_time if start_time is not None else t0
        self.realtime, self.loop, self.swap = realtime, loop, swap_iq
        self.name = f"WAV {'I/Q' if self.is_complex else 'audio'}: {os.path.basename(path)}"
        self._run = False

    @property
    def duration(self) -> float:
        return len(self.data) / self.fs

    def convert(self, chunk: np.ndarray) -> np.ndarray:
        dt = chunk.dtype
        x = chunk.astype(np.float32)
        if dt == np.int16:
            x /= 32768.0
        elif dt == np.int32:
            x /= 2147483648.0
        elif dt == np.uint8:
            x = (x - 128.0) / 128.0
        if self.is_complex:
            i, q = (x[:, 1], x[:, 0]) if self.swap else (x[:, 0], x[:, 1])
            return (i + 1j * q).astype(np.complex64)
        return x[:, 0].copy() if x.ndim == 2 else x

    def start(self, sink):
        self._run = True

        def run():
            block = int(self.fs * 0.05)
            n, pos, total = len(self.data), 0, 0
            wall0 = time.time()
            base = self.file_t0 if self.file_t0 is not None else wall0
            while self._run:
                if pos >= n:
                    if not self.loop:
                        sink(None, base + total / self.fs)
                        break
                    pos = 0
                chunk = self.data[pos:pos + block]
                pos += len(chunk)
                total += len(chunk)
                sink(self.convert(chunk), base + total / self.fs)
                if self.realtime:
                    lag = wall0 + total / self.fs - time.time()
                    if lag > 0:
                        time.sleep(lag)
        self._th = threading.Thread(target=run, daemon=True)
        self._th.start()

    def stop(self):
        self._run = False
