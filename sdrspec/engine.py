"""Processing engine: source -> spectrogram rows, demodulated audio, decoders.

Runs on a worker thread.  The GUI (or CLI) reads ``rf_rows`` / ``af_rows``
(deques of (f_first_hz, df_hz, dB_row, unix_time)) and ``events`` (queue of
(decoder_name, kind, payload)).
"""
from __future__ import annotations

import math
import queue
import threading
import traceback
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .decoders import make_decoder
from .dsp import Demodulator, Spectrogram, StreamResampler
from .hdradio import HD_MIN_FS, HDRadio, find_nrsc5
from .scan import Sweep
from .sigid import SignalID
from .sources import AudioOutput, Source

DECODER_FS = 12000.0
METER_NFFT = 4096


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.events: queue.Queue = queue.Queue()
        self.rf_rows: deque = deque(maxlen=64)
        self.af_rows: deque = deque(maxlen=64)
        self.q: queue.Queue = queue.Queue(maxsize=100)
        self.source: Source | None = None
        self.running = False
        self.finished = threading.Event()
        self.demod_cfg = dict(mode="AM", bw=6000.0, tune_hz=10e6, cw_pitch=700.0, agc=True)
        self.dial_hz = 10e6
        self.rf_nfft, self.af_nfft, self.rows_per_sec = 8192, 8192, 15.0
        self.decoder_cfg: dict[str, dict] = {}
        self.decoders: dict = {}
        self.audio_out_enabled, self.audio_out_device, self.volume = False, None, 0.5
        self.audio_out = None
        self.hd: HDRadio | None = None           # HD Radio (nrsc5) decoder, running while WFM + enabled
        self.hd_cfg = dict(enabled=False, exe=None, program=0)
        self._hd_key = None
        self.sigid: SignalID | None = None        # signal identification worker, while enabled
        self.sigid_cfg = dict(enabled=False, window=10000.0)
        self._sigid_warned = False
        self.recorder = None
        self.fs_audio = 48000.0
        # audio dBFS, RF dB in the passband, RF noise floor in dB per Hz (None until measured)
        self.stats = dict(dropped=0, level_db=-120.0, rf_db=-200.0, noise_dbhz=None)
        self._meter_win = np.blackman(METER_NFFT).astype(np.float32)
        self._meter_wait, self._meter_center, self._meter_acc, self._meter_k = 0, None, None, 0
        self._thread = None
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="sdrspec-rf-fft")
        self._acc, self._acc_n = [], 0
        self.scan: Sweep | None = None           # wide-band scan in progress
        self.scan_repeat = False
        self._scan_restore = 0.0                 # centre frequency to return to after the scan
        self._discard = 0                        # samples to drop after retuning back

    # ---------------------------------------------------------------- control
    def start(self, source: Source):
        self.stop()
        self.source = source
        self.finished.clear()
        self.stats["dropped"] = 0
        with self.lock:
            self._build()
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="sdrspec-engine")
        self._thread.start()
        source.start(self._sink)

    def stop(self):
        self.running = False
        self.scan, self._discard = None, 0
        if self.source:
            try:
                self.source.stop()
            except Exception:
                pass
        if self._thread:
            self._thread.join(2.0)
            self._thread = None
        with self.lock:
            self._stop_hd()
            self._stop_sigid()
            if self.audio_out:
                self.audio_out.close()
                self.audio_out = None
            self.stop_recording()
            for d in self.decoders.values():
                d.close()
            self.decoders = {}
        while not self.q.empty():
            self.q.get_nowait()

    def set_demod(self, **kw):
        with self.lock:
            self.demod_cfg.update({k: v for k, v in kw.items() if v is not None})

    def set_center(self, hz: float):
        if self.source:
            with self.lock:
                if self.scan is not None:        # the scan owns the tuner: apply when it ends
                    self._scan_restore = float(hz)
                else:
                    self.source.set_center(hz)

    # wide-band scan: step the tuner across [f_lo, f_hi] and stitch the spectra (see scan.py).
    # Normal processing (waterfalls, audio, decoders) pauses while a scan runs.
    def start_scan(self, f_lo: float, f_hi: float, nfft: int = 4096, dwell_s: float = 0.1,
                   settle_s: float = 0.2, repeat: bool = False) -> Sweep:
        src = self.source
        if not (self.running and src is not None):
            raise RuntimeError("press Start first")
        if not (src.is_complex and src.hardware_tuning):
            raise RuntimeError("a wide scan needs a tunable receiver (Airspy HF+ or SoapySDR source)")
        sw = Sweep(src.fs, f_lo, f_hi, nfft, dwell_s, settle_s)
        with self.lock:
            if self.scan is None:
                self._scan_restore = src.center_hz
            self.scan, self.scan_repeat = sw, repeat
            self._retune(sw.center)
        return sw

    def stop_scan(self):
        with self.lock:
            if self.scan is None:
                return
            self.scan = None
            if self.source and self.running:
                self._retune(self._scan_restore)
                self._discard = int(0.2 * self.source.fs)
            self.events.put(("scan", "scan_end", None))

    def _retune(self, hz: float):
        self.source.set_center(hz)
        while True:                              # samples already queued are from the old frequency
            try:
                item = self.q.get_nowait()
            except queue.Empty:
                return
            if item[0] is None:                  # keep an end-of-stream marker
                self.q.put_nowait(item)
                return

    def _scan_block(self, block, t):
        sw = self.scan
        seg = sw.feed(block)
        if seg is None:
            return
        self.events.put(("scan", "scan_seg", (sw, sw.sweep, sw.idx, seg, t)))
        if sw.advance() or self.scan_repeat:
            self._retune(sw.center)
        else:
            self.stop_scan()

    def set_fft(self, rf_nfft=None, af_nfft=None, rows_per_sec=None):
        with self.lock:
            self.rf_nfft = int(rf_nfft or self.rf_nfft)
            self.af_nfft = int(af_nfft or self.af_nfft)
            self.rows_per_sec = float(rows_per_sec or self.rows_per_sec)
            if self.running:
                self._make_specs()

    def set_decoder(self, name: str, enabled: bool, **kw):
        with self.lock:
            old = self.decoders.pop(name, None)
            if old:
                old.close()
            if enabled:
                self.decoder_cfg[name] = kw
                if self.running:
                    self.decoders[name] = self._make_decoder(name, kw)
            else:
                self.decoder_cfg.pop(name, None)

    def set_audio_out(self, enabled: bool, device=None, volume: float | None = None):
        with self.lock:
            if volume is not None:
                self.volume = volume
            if enabled == self.audio_out_enabled and device == self.audio_out_device and \
                    (self.audio_out is not None or not self.running or not enabled):
                return
            self.audio_out_enabled, self.audio_out_device = enabled, device
            if self.audio_out:
                self.audio_out.close()
                self.audio_out = None
            if enabled and self.running:
                self._open_audio_out()

    def set_hd(self, enabled: bool, exe: str | None = None, program: int = 0):
        """HD Radio (NRSC-5) decoding through nrsc5.exe.  Active only in WFM mode on a complex source."""
        with self.lock:
            self.hd_cfg.update(enabled=bool(enabled), exe=exe or None, program=int(program))

    def set_sigid(self, enabled: bool, window_hz: float | None = None):
        """Signal identification (sigid.py): guess the modulation of the strongest signal near the tuned
        frequency.  Needs an I/Q source.  Results arrive as ("SigID", "sigid", result) events."""
        with self.lock:
            self.sigid_cfg["enabled"] = bool(enabled)
            if window_hz:
                self.sigid_cfg["window"] = float(window_hz)
                if self.sigid is not None:
                    self.sigid.set_window(window_hz)
            self._sigid_warned = False
            if not enabled:
                self._stop_sigid()

    def _stop_sigid(self):
        if self.sigid is not None:
            sg, self.sigid = self.sigid, None
            sg.close()

    def _sigid_step(self, block, t):
        cfg, src, c = self.sigid_cfg, self.source, self.demod_cfg
        if not cfg["enabled"]:
            return
        if not src.is_complex:
            if not self._sigid_warned:
                self._sigid_warned = True
                self.events.put(("SigID", "error", "Signal ID needs an I/Q source (Airspy HF+, SoapySDR or an I/Q "
                                                   "file), not an audio input."))
            return
        if self.sigid is None:
            self.sigid = SignalID(self._emit_for("SigID"), cfg["window"])
        self.sigid.feed(block, c["tune_hz"] - src.center_hz, src.fs, src.center_hz, c["tune_hz"], t)

    def _stop_hd(self):
        if self.hd is not None:
            hd, self.hd, self._hd_key = self.hd, None, None
            hd.close()

    def _hd_step(self, block):
        """Feed the HD Radio decoder (start / restart / stop as the settings and tuning change)."""
        cfg, c, src = self.hd_cfg, self.demod_cfg, self.source
        if not (cfg["enabled"] and c["mode"] == "WFM" and src.is_complex):
            self._stop_hd()
            return
        key = (round(c["tune_hz"]), cfg["program"], cfg["exe"], self.audio_out_device)
        if self.hd is not None and (self.hd.dead or key != self._hd_key):
            was_dead = self.hd.dead
            self._stop_hd()
            if was_dead:                                 # nrsc5 died: don't restart it in a loop
                cfg["enabled"] = False
                return
        if self.hd is None:
            exe = find_nrsc5(cfg["exe"])
            if not exe:
                cfg["enabled"] = False
                self.events.put(("HD", "error", "nrsc5.exe not found - set its path in the HD Radio box. "
                                                "HD Radio decoding is off."))
                return
            if src.fs < HD_MIN_FS:
                cfg["enabled"] = False
                self.events.put(("HD", "error", "HD Radio needs a sample rate of 768000 (the digital "
                                                "sidebands are +-200 kHz wide). HD Radio decoding is off."))
                return
            try:
                self.hd = HDRadio(exe, src.fs, cfg["program"], self._emit_for("HD"),
                                  self.audio_out_device, lambda: self.volume)
            except OSError as e:
                cfg["enabled"] = False
                self.events.put(("HD", "error", f"could not start {exe}: {e}"))
                return
            self._hd_key = key
        self.hd.feed(block, c["tune_hz"] - src.center_hz)

    def start_recording(self, path: str):
        with self.lock:
            self.stop_recording()
            w = wave.open(path, "wb")
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(int(DECODER_FS))
            self.recorder = w

    def stop_recording(self):
        if self.recorder:
            self.recorder.close()
            self.recorder = None

    def wait_decoders(self, timeout=120.0):
        for d in list(self.decoders.values()):
            if hasattr(d, "join"):
                d.join(timeout)

    # ---------------------------------------------------------------- internals
    def _emit_for(self, name):
        return lambda kind, payload: self.events.put((name, kind, payload))

    def _make_decoder(self, name, kw):
        return make_decoder(name, self._emit_for(name), DECODER_FS, lambda: self.dial_hz, **kw)

    def _open_audio_out(self):
        try:
            self.audio_out = AudioOutput(self.fs_audio, self.audio_out_device)
        except Exception as e:
            self.events.put(("engine", "error", f"audio output: {e}"))
            self.audio_out = None

    def _make_specs(self):
        src = self.source
        self.rf_spec = Spectrogram(src.fs, self.rf_nfft, True, self.rows_per_sec) if src.is_complex else None
        self.af_spec = Spectrogram(self.fs_audio, self.af_nfft, False, self.rows_per_sec)

    def _build(self):
        src = self.source
        if src.is_complex:
            self.demod = Demodulator(src.fs, 48000.0)
            self.fs_audio = self.demod.fs_audio
        else:
            self.demod = None
            self.fs_audio = src.fs
        self._make_specs()
        self.to12k = StreamResampler(self.fs_audio, DECODER_FS)
        self._chunk = max(256, int(src.fs * 0.05))
        self._acc, self._acc_n = [], 0
        self.decoders = {n: self._make_decoder(n, kw) for n, kw in self.decoder_cfg.items()}
        if self.audio_out_enabled:
            self._open_audio_out()

    def _sink(self, block, t):
        if block is None:
            self._put((self._flush_acc(), t))
            self._put((None, t))
            return
        self._acc.append(block)
        self._acc_n += len(block)
        if self._acc_n >= self._chunk:
            self._put((self._flush_acc(), t))

    def _flush_acc(self):
        if not self._acc:
            return np.zeros(0, np.complex64 if self.source.is_complex else np.float32)
        data = self._acc[0] if len(self._acc) == 1 else np.concatenate(self._acc)
        self._acc, self._acc_n = [], 0
        return data

    def _put(self, item):
        if self.source.lossless:
            while self.running:
                try:
                    self.q.put(item, timeout=0.2)
                    return
                except queue.Full:
                    continue
        else:
            try:
                self.q.put_nowait(item)
            except queue.Full:
                self.stats["dropped"] += len(item[0]) if item[0] is not None else 0

    def _loop(self):
        while self.running:
            try:
                block, t = self.q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                with self.lock:
                    if block is None:
                        for d in self.decoders.values():
                            d.flush()
                        self.finished.set()
                        self.events.put(("engine", "eof", None))
                    elif len(block):
                        self._process(block, t)
            except Exception:
                self.events.put(("engine", "error", traceback.format_exc()))

    def _noise_meter(self, block):
        """RF noise floor (dB/Hz), independent of the waterfall settings: one FFT every 0.25 s,
        averaged since the last retune; the floor is the 20th percentile of the averaged bins."""
        src = self.source
        if src.center_hz != self._meter_center:              # retuned: start again, after settling
            self._meter_center, self._meter_acc, self._meter_k = src.center_hz, None, 0
            self._meter_wait = int(0.3 * src.fs)
            self.stats["noise_dbhz"] = None
        self._meter_wait -= len(block)
        if self._meter_wait > 0 or len(block) < METER_NFFT:
            return
        self._meter_wait = int(0.25 * src.fs)
        w = self._meter_win
        p = np.abs(np.fft.fft(block[:METER_NFFT] * w)) ** 2
        self._meter_acc = p if self._meter_acc is None else self._meter_acc + p
        self._meter_k += 1
        core = np.fft.fftshift(self._meter_acc)[METER_NFFT // 10:-METER_NFFT // 10]   # skip filter roll-off
        density = float(np.percentile(core, 20)) / self._meter_k / (src.fs * float(np.sum(w ** 2)))
        self.stats["noise_dbhz"] = 10 * math.log10(density + 1e-30)

    def _process(self, block, t):
        src = self.source
        if self.scan is not None:
            self._scan_block(block, t)
            return
        if self._discard > 0:
            self._discard -= len(block)
            return
        if src.is_complex:
            # the RF waterfall FFTs run on a helper thread alongside the demodulator (numpy and
            # scipy release the GIL, so the two use separate cores)
            spec, f0 = self.rf_spec, src.center_hz - src.fs / 2
            job = self._pool.submit(spec.process, block)
            c = self.demod_cfg
            self.demod.configure(mode=c["mode"], bw=c["bw"], offset=c["tune_hz"] - src.center_hz,
                                 cw_pitch=c["cw_pitch"], agc=c["agc"])
            raw, out = self.demod.process(block)
            self._hd_step(block)
            self._sigid_step(block, t)
            for row in job.result():
                self.rf_rows.append((f0, spec.df, row, t))
            self.stats["rf_db"] = 10 * math.log10(self.demod.rf_power + 1e-20)
            self._noise_meter(block)
        else:
            raw = block.astype(np.float32, copy=False)
            out = raw
        if not len(raw):
            return
        self.stats["level_db"] = 10 * math.log10(float(np.mean(raw.astype(np.float64) ** 2)) + 1e-20)
        for row in self.af_spec.process(raw):
            self.af_rows.append((0.0, self.af_spec.df, row, t))
        if self.hd is not None:
            # HD Radio is on: its blender owns the speaker.  It gets the analog audio and plays the digital
            # audio lined up with it, filling lost packets from the analog (see hdblend.py)
            self.hd.push_analog(raw, self.audio_out_enabled)
        elif self.audio_out is not None:
            self.audio_out.write(out * self.volume)
        d12 = self.to12k.process(raw)
        for d in self.decoders.values():
            d.feed(d12, t)
        if self.recorder:
            self.recorder.writeframes(np.clip(d12 * 32767, -32767, 32767).astype("<i2").tobytes())
