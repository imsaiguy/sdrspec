# sdrspec — SDR spectrogram viewer & time-signal decoder

Live RF and audio waterfalls from an **Airspy HF+ / HF+ Discovery** (direct), any **SoapySDR**
device, the **audio output of SDR#** (via a virtual audio cable), or **WAV recordings**
(mono audio or SDR# I/Q baseband files). Includes demodulation (AM / USB / LSB / CW / NFM)
and built-in decoders for **FT8, FT4, WSPR, CW, RTTY, NAVTEX, HF weather fax** and the time
stations **WWVB, WWV/WWVH, DCF77, MSF, JJY**. None of them needs WSJT-X or fldigi.

## Install

1. Install Python 3.10+ from python.org ("Install for me only", tick "Add python.exe to PATH").
2. Double-click **`setup.bat`**. It creates `.venv`, installs the packages and lists your audio
   devices / Airspy DLL.
3. Start the program with **`run.bat`**.

**Lab PC without internet:** on a PC *with* internet run `setup.bat download` (or
`setup.bat download 3.12` to match the lab PC's Python version). That fills a `wheels\` folder
(about 150 MB). Copy the whole folder to the lab PC and run `setup.bat` there; it installs offline
from `wheels\`.

Copy the program without `.venv` (it only works on the PC that created it). If it gets copied
anyway, `setup.bat` detects it and rebuilds it. `setup.bat /quiet` runs without prompts.

Optional extras:

| For | Install |
|---|---|
| WSPR (optional) | Built-in decoder needs nothing. Optionally [WSJT-X](https://wsjt.sourceforge.io/)'s `wsprd.exe` (a few dB more sensitive) |
| HD Radio (FM digital) | `nrsc5.exe` from [theori-io/nrsc5](https://github.com/theori-io/nrsc5) (no official Windows download: build it with MSYS2, step by step in [BUILD_NRSC5.md](BUILD_NRSC5.md)). Put `nrsc5.exe` and its DLLs in this folder, or set the path in the *HD Radio* box |
| SDR# audio input | [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) |
| Direct Airspy | nothing — uses the `airspyhf.dll` from your SDR# folder |
| SoapySDR | PothosSDR / radioconda Python with SoapySDR bindings |

## Sources

* **Airspy HF+ (direct)** — wideband I/Q (192–912 kS/s). Pick the centre frequency and sample
  rate; click anywhere on the RF waterfall to tune. **Close SDR# first**: only one program can
  own the radio. If the DLL isn't auto-detected, point the *DLL* field at `airspyhf.dll` in the
  SDR# folder.
* **Audio input (SDR#)** — in SDR# set *Audio → Output* to `CABLE Input (VB-Audio Virtual Cable)`;
  in sdrspec pick `CABLE Output`. Mode, bandwidth and frequency are then set in SDR#; enter
  the SDR# dial frequency in *SDR# dial* (used for WSPR spot frequencies). Picking a preset
  shows the SDR# settings to use.
* **Audio input – stereo I/Q** — for sound-card I/Q receivers.
* **WAV file** — SDR# baseband recordings (`SDRSharp_YYYYMMDD_HHMMSSZ_<freq>Hz_IQ.wav`) give
  the centre frequency and start time automatically, so WSPR / WWV timing works on playback.

## FM broadcast and HD Radio

Mode **WFM** receives broadcast FM (87.5–108 MHz, Airspy HF+ VHF input) in mono with 75 µs
de-emphasis (`WFM_DEEMPHASIS` in `dsp.py`; 50 µs for Europe). Use the 768000 sample rate. Pick an
*FM broadcast* preset or type a station into *Tune* (kHz).

Tick **Auto-decode HD Radio** (*HD Radio* box, WFM mode only) to decode the digital HD Radio
(NRSC-5) signal that many US stations send beside the analog one. sdrspec hands the tuned station to
the open-source `nrsc5.exe` and plays its digital audio (stereo, HD1–HD4 selectable). Station
name, artist and title and the MER / BER signal quality are shown in the box. Needs `nrsc5.exe`
(see *Optional extras*) and the 768000 sample rate. A mistuned station will not lock.

Like a car radio's "blend", HD1 is mixed with the analog audio of the same station. The digital
audio runs about 2.5 s ahead of the analog, and on a weak signal nrsc5 loses audio packets (about
46 ms of silence each). sdrspec measures the lead by matching the loudness patterns of the two
streams (this takes 20–30 s after the signal locks; the analog plays meanwhile), delays the digital
audio to line up with the analog and fills every lost packet from the analog with a short
crossfade and matched loudness. The box shows how much of the sound came from the analog.
HD2–HD4 have no analog twin and are played straight, so they can drop out on a weak signal.

## Signal ID (what kind of signal is this?)

Tick **Identify signal type** (*Signal ID (beta)* box) and a small window ranks the most likely
modulations of the strongest signal near the tuned frequency. Pick the search window (±2 to ±20 kHz)
so the tuning does not have to be exact; the window reports where the signal really is. It needs an
I/Q source (Airspy HF+, SoapySDR, I/Q file), not an audio input. Closing the window switches the
feature off.

For the best guess it shows the confidence, the full ranking (hover a name to see why) and what it
measured: frequency, occupied bandwidth, symbol rate (baud), tone shift or number of tones, carrier
and sidebands, signal strength, on/off timing (keying, 15 s FT8 / 2 min WSPR slots), typical users
and, where a waveform gives it away, a country hint. A first guess comes after about 10 s; timing
based ones (FT8, WSPR, slow beacons) need 1–2 minutes of observation.

Recognised: CW, carrier / tone, FT8, FT4, WSPR, RTTY / FSK (NAVTEX / SITOR-B), multi-tone FSK, PSK31,
weather fax, AM (broadcast, time stations, the UVB-76 "Buzzer"), SSB voice, narrow FM, OFDM / DRM-like,
wideband FM, HD Radio, pulsed radar and chirp sounders, and fingerprints of military data modems
(ALE, STANAG 4285 / MIL-STD-188-110 style 8-PSK, Link 11-style multi-tone). Nothing is decoded.

**Limits:** this is a classifier built from the *shape* of the signal and was tuned on synthetic
signals, not yet on a large set of off-air recordings. Weak, fading or overlapping signals are
often "Unknown". The military and government entries (modes, typical users, countries) are written
from memory of public information; they are hints, never proof, and a country is only named when the
signal is distinctive (such as the Buzzer).

## Display extras

* **Clear all plots** (Display box) erases the RF and audio waterfalls, the signal-level plot and
  the wide scan. Reception carries on; decoder text and spots are kept.
* **Wide scan...** (Display box) steps the receiver across a frequency range (e.g. 0 – 30 MHz),
  averages a few FFTs at each step, keeps the clean middle 75 % of every capture and stitches
  the pieces into one spectrum far wider than the sample rate. Needs a tunable source (Airspy
  HF+ direct or SoapySDR) that is already started. Set the range, FFT size (resolution) and
  dwell time per step; *Repeat* keeps sweeping, *Peak hold* keeps the maximum of all sweeps.
  Click the plot to tune the receiver there; *Save PNG* / *Save CSV* export the result. The
  waterfalls, audio and decoders pause while a scan runs and resume where they were afterwards.
  Below the spectrum is a **waterfall of the whole scanned range**: by default one line is added
  after every full pass (tick *Repeat*). For recordings over hours or days set *one line per*
  to an interval from 10 s to 1 hour: all the passes made in that time are averaged into one
  line, and *keep* sets how many lines are held (e.g. one line per 5 min x 576 lines = 2 days).
  The PC is kept awake while a repeating scan runs, and *Save PNG* includes the waterfall with
  a UTC time axis.

## WSPR reports to wsprnet.org

Tick **Upload WSPR spots to wsprnet.org** (Decoders box) and enter your callsign and Maidenhead
locator. Every decoded spot is then reported the same way WSJT-X does it, and the result is
shown in the decoder log. Only live reception is reported, never WAV playback. The dial
frequency must be right (with the SDR# audio source, enter it in *SDR# dial*) and the PC clock
within ~1 s of UTC. Spots whose callsign is still an unresolved hash (`<...>`) are skipped, and so are spots of
your own callsign (including portable forms such as `K1ABC/P`), so receiving your own
transmitter is never reported.

### WSPR band hopping

Tick **WSPR band hop every N cycle(s)** (Decoders box) and choose the bands with the *Bands*
button. The receiver listens to each ticked band for N complete 2-minute cycles, then moves to
the next, changing 2.5 s before the even minute (after one transmission has ended and before the
next begins). The decoder records the dial frequency that was in use while each cycle was
received, so spots are logged and uploaded with the right frequency even though the radio has
already moved on by the time the cycle is decoded; a cycle during which the frequency changed is
skipped. Needs the Airspy HF+ or SoapySDR source. Choosing a preset by hand stops the hopping.

## Time-station survey (WWVB / WWV)

**Time-station survey...** (Decoders box) opens a window that visits WWVB 60 kHz and WWV 2.5, 5,
10, 15, 20 and 25 MHz in turn for N seconds each (untick the ones you don't want). Audio plays
and the WWVB / WWV decoders run as usual; decoded times in the log are tagged with the frequency
they came from. Each visit adds one point per station to two graphs sharing a UTC time axis:
RF level in the demodulator passband (or signal-to-noise with *RF as SNR*) and demodulated audio
level, one coloured line per station, so you can watch propagation on all of them at once.
Allow 120 s or more per visit if you want a decoded time on every visit (a frame takes a minute).
With the receiver's HF AGC on, absolute RF levels on different bands aren't directly comparable;
use *RF as SNR* or turn the AGC off. *Save PNG* / *Save CSV* export the survey.

## Decoders

All decoders work on the *raw* demodulated audio (before the speaker AGC), resampled to 12 kS/s.

| Signal | Set up | Notes |
|---|---|---|
| **WWVB** 60 kHz | Preset "WWVB": CW, 200 Hz BW, carrier → 1 kHz tone. In SDR#: CW (or USB 59.000 kHz), AGC **off** | Carrier tone found automatically. A 60 kHz antenna/loop helps a lot; best at night. Decodes the amplitude code (0.2/0.5/0.8 s). |
| **WWV / WWVH** 2.5–25 MHz | Preset "WWV": AM, 8 kHz BW. In SDR#: AM, AGC slow/off, low-cut filter off | Decodes the 100 Hz BCD sub-carrier. Minute sync comes from the second-0 hole, two consecutive frames, or the PC clock (±2 s). |
| **WSPR** | Preset per band: USB, dial = standard WSPR dial frequency | Every even minute the 2-minute cycle is decoded by the built-in decoder (`decoders/wspr_native.py`: sync search, Fano decoding, message types 1/2/3), or by WSJT-X's `wsprd` if selected. **PC clock must be within ~1 s of UTC.** Spots appear in the *WSPR spots* tab. |
| **CW (Morse)** | Preset "CW <band>": CW mode, 500 Hz BW; click a signal on the RF waterfall. In SDR#: CW, narrow filter | Tone found automatically (or set *CW tone*). Speed learned automatically (5–60 WPM), with a squelch so noise isn't printed. Text appears in the *CW* tab. Copies cleanly down to about 3 dB SNR in 500 Hz; the first character or two may be wrong while it learns the speed. One signal at a time: use a narrow filter. |
| **FT8 / FT4** | Preset per band: USB, standard dial (e.g. 14.074 / 14.080 MHz) | Decodes every 15 s (FT8) / 7.5 s (FT4) cycle, all signals in 200–3000 Hz. Coherent multi-symbol demodulation, LDPC belief propagation + OSD, CRC check; standard, free-text and nonstandard/hashed-call messages. Synthetic tests: FT8 reliable to about −20 dB, FT4 to −16 dB (WSJT-X: −21 / −17.5). **PC clock within ~1 s.** Results go to the *Spots* tab. |
| **DCF77 / MSF / JJY** | Presets: CW, carrier → 1 kHz tone | German, UK and Japanese LF time stations. Times shown in UTC and local station time (CET/CEST, GMT/BST, JST). JJY sends a Morse ID instead of the year at minutes 15 and 45, so those frames are rejected. |
| **RTTY** | Presets: ham 20/40 m (45.45 Bd, 170 Hz) or DWD weather (50 Bd, 450 Hz); set *Bd* / *shift* | Tone pair found automatically; polarity (normal/reversed) chosen automatically from stop-bit checks; a squelch keeps noise quiet. ITA2 with unshift-on-space. |
| **NAVTEX** | Presets 518 / 490 / 4209.5 kHz (USB, dial 1 kHz low) | SITOR-B: bit clock, character alignment, polarity and DX/RX order all recovered automatically; errors corrected from the repeated copy. Message headers (station, type, number) are logged. |
| **Weather fax** | Presets for NOAA (Boston, New Orleans, Pt. Reyes), Halifax and Hamburg (USB, dial 1.9 kHz low) | Start tone opens a new chart, phasing aligns the left edge and corrects slant, stop tone saves a PNG to `~/sdrspec_fax`. Set *LPM*/*IOC* (normally 120/576); *slant* adds manual correction. |

For each decoded WWV/WWVB frame the log also shows the PC clock offset against the signal. This
includes audio latency and radio propagation delay, so treat it as approximate (±50 ms).

## Saving spectrograms

* GUI: **Save RF PNG** / **Save audio PNG** render the current waterfall with axes and a colour bar.
* Offline, from any WAV:
  ```
  python -m sdrspec spectrogram recording.wav -o out.png --nfft 8192
  python -m sdrspec spectrogram wspr.wav --nfft 32768 --fmin 1400 --fmax 1600
  ```

## Command line

```
python -m sdrspec decode rec.wav --wwvb                     # audio recording
python -m sdrspec decode SDRSharp_..._10000000Hz_IQ.wav --wwv --tune 10e6 --mode AM --bw 8000
python -m sdrspec decode wspr.wav --wspr --dial 14.0956e6 --start-time 2026-10-31T14:20:00
python -m sdrspec testsignal wwvb test.wav --minutes 3      # synthetic signal, no radio needed
python -m sdrspec decode cw_recording.wav --cw
python -m sdrspec testsignal cw cw.wav --text "CQ DE K1ABC K" --wpm 22 --snr 8 --jitter 0.1
python -m sdrspec testsignal wspr wspr_20261031_142000Z.wav --start 2026-10-31T14:20:00 --snr -24
python -m sdrspec testsignal ft8 ft8_20261031_142000Z.wav --start 2026-10-31T14:20:00 --snr -12
python -m sdrspec decode ft8_20261031_142000Z.wav --ft8 --dial 14.074e6
python -m sdrspec decode rtty.wav --rtty --baud 50 --shift 450
python -m sdrspec decode navtex.wav --navtex
python -m sdrspec decode fax.wav --fax --fax-dir charts
python -m sdrspec decode dcf.wav --dcf77          # also --msf --jjy
python -m sdrspec testsignal {dcf77|msf|jjy|rtty|navtex|fax|ft4} out.wav
python -m sdrspec devices                                   # audio devices, DLL / wsprd detection
python -m pytest tests                                      # self-tests
```

## Layout

```
sdrspec/
  sources.py    Airspy HF+ (ctypes), SoapySDR, audio in/out, WAV
  dsp.py        polyphase resampler, NCO, demodulator, spectrogram
  engine.py     worker thread wiring sources -> waterfalls / audio / decoders
  sigid.py      Signal ID: modulation classifier for the strongest signal near the tuned frequency
  decoders/     wwvb.py, wwv.py, lftime.py (DCF77/MSF/JJY), wspr*.py, ft8.py (FT8/FT4),
                cw.py, fsk.py (RTTY/NAVTEX), wefax.py, common.py
  app.py        Qt GUI (PySide6 + pyqtgraph)
  cli.py        command line
  testsignals.py  synthetic signals for every decoder
```

## Limitations

* **Every decoder has been tested only against synthetic signals** built from the published
  formats, not yet against off-air recordings. Real signals (fading, interference, drift) will
  be harder. If one won't decode, record it (*Record decoder audio*) and run `decode -v` on the file.
* NAVTEX's CCIR 476 character table and the WWV/DCF77/MSF/JJY bit maps were written from
  memory of the specifications. The NAVTEX table is consistent: all 35 valid codes are
  assigned. A mistake would show up as wrong characters or rejected frames.
* FT8/FT4 and WSPR make a single pass with no signal subtraction, so on a crowded band WSJT-X
  will find more of the weak signals.
* WWVB's phase-modulated (BPSK) time code is not decoded, only the amplitude code.
* The built-in WSPR decoder decodes synthetic signals down to about −28 dB SNR. It does a single
  pass without subtracting decoded signals, so it can miss weak signals that overlap stronger
  ones; WSJT-X's `wsprd` handles those.
* The Airspy HF+ supports only fixed sample rates (taken from the device). The bandwidth setting
  is the demodulator filter.

## License

sdrspec's own code is released under the [MIT License](LICENSE), copyright (c) 2026 imsai_guy.
The third-party programs and libraries below are not covered by it; each keeps its own license.

## Third-party software and licenses

* **`nrsc5.exe`** (HD Radio decoder) is free software under the **GNU General Public License,
  version 3 or later**. It is not part of sdrspec; sdrspec only runs it as a separate program.
  Source code and license: <https://github.com/theori-io/nrsc5> (the included copy was built from
  commit `631abc1`, <https://github.com/theori-io/nrsc5/commit/631abc16f0c09537c3acedba65dd18a7d0c15866>,
  with MSYS2 and static linking, so it also contains its libraries: FFTW, libao and libusb, under
  their own licenses). You may rebuild it from that source and replace the file.
* `airspyhf.dll`, `airspy.dll`, `libusb-1.0.dll`, `portaudio.dll`, `pthreadVC2.dll` and
  `shark.dll` are third-party libraries under their own licenses (Airspy: <https://github.com/airspy>,
  libusb: <https://libusb.info>, PortAudio: <http://www.portaudio.com>).
