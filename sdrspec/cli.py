"""Command line: GUI launcher, offline spectrogram PNGs, offline decoding, test signals.

  python -m sdrspec                       # GUI
  python -m sdrspec spectrogram rec.wav -o rec.png [--fmin 1400 --fmax 1600]
  python -m sdrspec decode rec.wav --wwvb | --wwv | --wspr --dial 14.0956e6
  python -m sdrspec decode SDRSharp_..._10000000Hz_IQ.wav --wwv --tune 10e6 --mode AM
  python -m sdrspec testsignal wwvb wwvb_test.wav
  python -m sdrspec testsignal wspr wspr_test.wav --snr -22 --message "K1ABC FN42 37"
  python -m sdrspec devices
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import sys
import time

import numpy as np


def cmd_spectrogram(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .dsp import Spectrogram
    from .sources import WavFileSource
    src = WavFileSource(a.wav, center_hz=a.center, realtime=False)
    start = int((a.start or 0) * src.fs)
    stop = len(src.data) if not a.duration else min(len(src.data), start + int(a.duration * src.fs))
    dur = (stop - start) / src.fs
    rps = a.rows or min(20.0, max(0.2, 1500.0 / max(dur, 1e-3)))
    spec = Spectrogram(src.fs, a.nfft, src.is_complex, rps)
    rows = []
    blk = int(src.fs)
    for i in range(start, stop, blk):
        rows += spec.process(src.convert(src.data[i:min(i + blk, stop)]))
    if not rows:
        sys.exit("file too short for this FFT size")
    img = np.array(rows)
    freqs = spec.freqs + (src.center_hz if src.is_complex else 0.0)
    sel = np.ones(len(freqs), bool)
    if a.fmin is not None:
        sel &= freqs >= a.fmin
    if a.fmax is not None:
        sel &= freqs <= a.fmax
    img, freqs = img[:, sel], freqs[sel]
    scale, unit = (1e3, "kHz") if src.is_complex else (1.0, "Hz")
    hi = np.percentile(img, 99.9) if a.vmax is None else a.vmax
    lo = hi - a.range
    fig, ax = plt.subplots(figsize=(a.width, a.height), dpi=110)
    t0 = (a.start or 0)
    im = ax.imshow(img, aspect="auto", origin="lower", cmap=a.cmap, vmin=lo, vmax=hi,
                   extent=(freqs[0] / scale, freqs[-1] / scale, t0, t0 + len(rows) / rps),
                   interpolation="nearest")
    ax.set_xlabel(f"Frequency ({unit})")
    ax.set_ylabel("Time (s)")
    when = f"  start {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime(src.file_t0))}" if src.file_t0 else ""
    ax.set_title(f"{os.path.basename(a.wav)}  fs={src.fs:g}  nfft={a.nfft}  RBW={spec.df:.2f} Hz{when}", fontsize=9)
    fig.colorbar(im, ax=ax, label="dB")
    fig.tight_layout()
    out = a.output or os.path.splitext(a.wav)[0] + ".png"
    fig.savefig(out)
    print(f"wrote {out}  ({len(rows)} rows x {len(freqs)} bins)")


def cmd_decode(a):
    from .engine import Engine
    from .sources import WavFileSource
    src = WavFileSource(a.wav, center_hz=a.center, realtime=False,
                        start_time=a.start_time.timestamp() if a.start_time else None)
    if src.file_t0 is None and (a.wspr or a.ft8 or a.ft4):
        print("note: file start time unknown (no SDR#-style name); using 'now'. Pass --start-time "
              "so WSPR/FT8/FT4 cycles line up.", file=sys.stderr)
    e = Engine()
    tune = a.tune if a.tune is not None else (a.dial if a.dial else src.center_hz)
    e.dial_hz = a.dial or tune
    e.set_demod(mode=a.mode, bw=a.bw, tune_hz=tune, cw_pitch=a.pitch, agc=False)
    wanted = {
        "WWVB": a.wwvb and dict(tone_hz=a.tone), "WWV": a.wwv and {},
        "DCF77": a.dcf77 and dict(tone_hz=a.tone), "MSF": a.msf and dict(tone_hz=a.tone),
        "JJY": a.jjy and dict(tone_hz=a.tone),
        "WSPR": a.wspr and dict(backend="wsprd" if a.wsprd else "native", wsprd_path=a.wsprd, deep=a.deep),
        "FT8": a.ft8 and {}, "FT4": a.ft4 and {},
        "CW": a.cw and dict(tone_hz=a.cw_tone),
        "RTTY": a.rtty and dict(baud=a.baud, shift=a.shift, polarity=a.polarity),
        "NAVTEX": a.navtex and {},
        "FAX": a.fax and dict(lpm=a.lpm, ioc=a.ioc, outdir=a.fax_dir),
    }
    for name, kw in wanted.items():
        if kw is not False and kw is not None:
            e.set_decoder(name, True, **kw)
    if not e.decoder_cfg:
        sys.exit("choose at least one decoder, e.g. --ft8, --wwv, --rtty (see --help)")
    print(f"{src.name}: {src.duration:.1f} s, {'I/Q' if src.is_complex else 'audio'} @ {src.fs:g} S/s"
          + (f", centre {src.center_hz / 1e3:.3f} kHz, tune {tune / 1e3:.3f} kHz {a.mode}" if src.is_complex else ""))
    e.start(src)
    texts: dict[str, list] = {}

    def drain():
        while not e.events.empty():
            name, kind, p = e.events.get_nowait()
            if kind == "frame":
                print(f"{name:5s} FRAME  {p['text']}")
                if a.verbose:
                    print(f"      bits  {p['bits']}")
            elif kind == "spot":
                print(f"{name:5s} {p['utc']} {p['snr']:+3d} dB {p['dt']:+.1f} s {p['freq_mhz']:.6f} MHz "
                      f"drift {p['drift']:+d}  {p['message']}")
            elif kind == "text":
                texts.setdefault(name, []).append(p)
                sys.stdout.write(p)
                sys.stdout.flush()
            elif kind == "message":
                print(f"\n{name} MESSAGE station {p['station']} ({p['subject']}) no. {p['number']}")
            elif kind == "fax_saved":
                print(f"FAX   chart saved: {p}")
            elif kind == "status":
                print(f"{name:5s} {p}")
            elif kind == "error":
                print(f"ERROR {p}")
            elif kind == "bit" and a.verbose:
                pos, sym, w = p
                print(f"{name:5s} bit pos={pos if pos is not None else '?':>2} {sym} width={w:.3f}s")
    while not e.finished.wait(0.2):
        drain()
    e.wait_decoders()
    drain()
    e.stop()
    for name, parts in texts.items():
        print(f"\n{name} text:\n" + "".join(parts).strip())


def cmd_testsignal(a):
    from scipy.io import wavfile

    from . import testsignals
    start = a.start or dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    secs = int(a.minutes * 60)
    if a.message is None:
        a.message = ("CQ K1ABC FN42; K1ABC W9XYZ -11; W9XYZ K1ABC R-09" if a.kind in ("ft8", "ft4")
                     else "K1ABC FN42 37")
    if a.kind == "navtex" and a.text.startswith("CQ CQ"):
        a.text = "ZCZC EA42\nNAVTEX TEST. GALE WARNING AREA 4, WIND SW 8.\nNNNN"
    if a.kind == "wwvb":
        x = testsignals.wwvb_audio(start, secs, snr_db=a.snr)
    elif a.kind == "wwv":
        x = testsignals.wwv_audio(start, secs, snr_db=a.snr)
    elif a.kind == "cw":
        x = testsignals.cw_audio(a.text, a.wpm, a.pitch, snr_db=a.snr, jitter=a.jitter)
    elif a.kind in ("dcf77", "msf", "jjy"):
        x = testsignals.lf_time_audio(a.kind, start, secs, snr_db=a.snr)
    elif a.kind == "rtty":
        x = testsignals.rtty_audio(a.text, a.baud, a.shift, snr_db=a.snr)
    elif a.kind == "navtex":
        x = testsignals.navtex_audio(a.text, snr_db=a.snr)
    elif a.kind == "fax":
        x = testsignals.wefax_audio(testsignals.fax_test_chart(), snr_db=a.snr)
    elif a.kind in ("ft8", "ft4"):
        msgs = [(m.strip(), 800 + 400 * i, a.snr - 3 * i, 0.1 * i) for i, m in enumerate(a.message.split(";"))]
        x = testsignals.ftx_audio(start, secs, msgs, a.kind.upper())
    else:
        x = testsignals.wspr_audio(start, secs, a.message, snr_db=a.snr)
    secs = len(x) // 12000
    out = a.output or start.strftime(f"{a.kind}_test_%Y%m%d_%H%M%SZ.wav")
    wavfile.write(out, 12000, (x / max(1e-9, np.abs(x).max()) * 0.8 * 32767).astype(np.int16))
    print(f"wrote {out}: {secs} s of synthetic {a.kind.upper()} starting {start:%Y-%m-%d %H:%M:%S} UTC")


def cmd_devices(a):
    from .decoders import find_wsprd
    from .sources import dll_machine, find_airspyhf_dll, list_audio_devices, python_machine
    ok = find_airspyhf_dll()
    other = None if ok else find_airspyhf_dll(any_arch=True)
    print("python       :", python_machine())
    if ok:
        print("airspyhf.dll :", ok, f"[{dll_machine(ok)}]")
    elif other:
        print("airspyhf.dll : WRONG TYPE -", other, f"is {dll_machine(other)}; need {python_machine()}")
    else:
        print("airspyhf.dll : not found")
    print("wsprd        :", find_wsprd() or "not found")
    try:
        import SoapySDR
        print("SoapySDR     :", [dict(d) for d in SoapySDR.Device.enumerate()])
    except ImportError:
        print("SoapySDR     : not installed (optional)")
    print("audio inputs :")
    for i, n in list_audio_devices("input"):
        print(f"  [{i}] {n}")
    print("audio outputs:")
    for i, n in list_audio_devices("output"):
        print(f"  [{i}] {n}")


def _utc(s):
    t = dt.datetime.fromisoformat(s)
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sdrspec", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("gui", help="start the GUI (default)")

    s = sub.add_parser("spectrogram", help="render a WAV (audio or I/Q) to a PNG spectrogram")
    s.add_argument("wav")
    s.add_argument("-o", "--output")
    s.add_argument("--nfft", type=int, default=4096)
    s.add_argument("--rows", type=float, help="spectrogram lines per second (default: auto)")
    s.add_argument("--fmin", type=float, help="Hz (absolute RF for I/Q files)")
    s.add_argument("--fmax", type=float)
    s.add_argument("--center", type=float, help="I/Q centre frequency, Hz (default: from SDR# filename)")
    s.add_argument("--start", type=float, help="seconds into file")
    s.add_argument("--duration", type=float)
    s.add_argument("--range", type=float, default=70.0, help="dB dynamic range")
    s.add_argument("--vmax", type=float)
    s.add_argument("--cmap", default="turbo")
    s.add_argument("--width", type=float, default=12)
    s.add_argument("--height", type=float, default=7)

    d = sub.add_parser("decode", help="run decoders on a WAV file (audio or I/Q)")
    d.add_argument("wav")
    g = d.add_argument_group("decoders")
    for flag, hlp in (("wwvb", "WWVB 60 kHz"), ("wwv", "WWV/WWVH"), ("dcf77", "DCF77 77.5 kHz"),
                      ("msf", "MSF 60 kHz"), ("jjy", "JJY 40/60 kHz"), ("wspr", "WSPR"), ("ft8", "FT8"),
                      ("ft4", "FT4"), ("cw", "Morse code"), ("rtty", "RTTY"), ("navtex", "NAVTEX"),
                      ("fax", "HF weather fax")):
        g.add_argument(f"--{flag}", action="store_true", help=hlp)
    d.add_argument("--cw-tone", type=float, default=0.0, help="CW tone in audio, Hz (0 = auto)")
    d.add_argument("--baud", type=float, default=45.45, help="RTTY baud (45.45, 50, 75, 100)")
    d.add_argument("--shift", type=float, default=170, help="RTTY shift, Hz (170, 450, 850)")
    d.add_argument("--polarity", default="auto", choices=["auto", "normal", "reverse"])
    d.add_argument("--lpm", type=float, default=120, help="fax lines per minute")
    d.add_argument("--ioc", type=int, default=576, choices=[576, 288])
    d.add_argument("--fax-dir", help="folder for saved fax charts (default ./fax)")
    d.add_argument("--tune", type=float, help="I/Q files: frequency to demodulate, Hz")
    d.add_argument("--center", type=float, help="I/Q files: centre frequency, Hz")
    d.add_argument("--mode", default="AM", choices=["AM", "USB", "LSB", "CW", "NFM", "WFM"])
    d.add_argument("--bw", type=float, default=6000)
    d.add_argument("--pitch", type=float, default=1000)
    d.add_argument("--dial", type=float, help="WSPR dial frequency, Hz")
    d.add_argument("--tone", type=float, default=0.0, help="LF time-station carrier tone in audio (0 = auto)")
    d.add_argument("--wsprd", help="use WSJT-X wsprd.exe at this path instead of the built-in decoder")
    d.add_argument("--deep", action="store_true")
    d.add_argument("--start-time", type=_utc, help="UTC time of first sample, e.g. 2026-10-31T14:20:00")
    d.add_argument("-v", "--verbose", action="store_true")

    t = sub.add_parser("testsignal", help="write a synthetic test WAV (12 kHz audio) for any decoder")
    t.add_argument("kind", choices=["wwvb", "wwv", "dcf77", "msf", "jjy", "wspr", "ft8", "ft4", "cw", "rtty",
                                    "navtex", "fax"])
    t.add_argument("--text", default="CQ CQ DE K1ABC K1ABC K", help="CW / RTTY / NAVTEX text")
    t.add_argument("--baud", type=float, default=45.45)
    t.add_argument("--shift", type=float, default=170)
    t.add_argument("--wpm", type=float, default=20)
    t.add_argument("--pitch", type=float, default=700)
    t.add_argument("--jitter", type=float, default=0.0, help="CW timing jitter (0.15 = sloppy fist)")
    t.add_argument("output", nargs="?")
    t.add_argument("--minutes", type=float, default=3)
    t.add_argument("--snr", type=float, default=10, help="dB (WSPR: in 2500 Hz, e.g. -20)")
    t.add_argument("--message", default=None,
                   help="WSPR: 'CALL GRID DBM'; FT8/FT4: messages separated by ';'")
    t.add_argument("--start", type=_utc)

    sub.add_parser("devices", help="list audio devices, find airspyhf.dll and wsprd")
    a = ap.parse_args(argv)
    if a.cmd in (None, "gui"):
        from .app import main as gui_main
        return gui_main()
    return {"spectrogram": cmd_spectrogram, "decode": cmd_decode, "testsignal": cmd_testsignal,
            "devices": cmd_devices}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
