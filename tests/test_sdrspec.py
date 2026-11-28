"""Run with:  python -m pytest tests   (or just: python tests/test_sdrspec.py)"""
import datetime as dt
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sdrspec import testsignals                       # noqa: E402
from sdrspec.decoders import WWVBDecoder, WWVDecoder  # noqa: E402
from sdrspec.decoders.wspr import parse_wsprd_output  # noqa: E402
from sdrspec.dsp import Demodulator, Spectrogram, StreamResampler  # noqa: E402

UTC = dt.timezone.utc


def _feed(decoder_cls, audio, t0, fs=12000, clock_offset=0.0, **kw):
    events = []
    d = decoder_cls(lambda k, p: events.append((k, p)), fs, **kw)
    blk = 600
    for i in range(0, len(audio), blk):
        x = audio[i:i + blk]
        d.feed(x, t0 + (i + len(x)) / fs + clock_offset)
    return [p for k, p in events if k == "frame"], events


def _peak_hz(x, fs):
    p = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / fs)[np.argmax(p)]


def test_resampler_blockwise_matches_oneshot():
    fs_in, fs_out = 912000, 48000
    n = np.arange(int(fs_in * 0.2))
    x = np.exp(2j * np.pi * 3000 * n / fs_in).astype(np.complex64)
    one = StreamResampler(fs_in, fs_out).process(x)
    r = StreamResampler(fs_in, fs_out)
    parts = np.concatenate([r.process(x[i:i + 7919]) for i in range(0, len(x), 7919)])
    assert len(parts) == len(one)
    assert np.allclose(parts, one, atol=1e-4)
    assert abs(_peak_hz(one.real, fs_out) - 3000) < 10
    assert abs(np.abs(one[2000:]).mean() - 1.0) < 0.01


def test_resampler_odd_ratio():
    r = StreamResampler(44100, 12000)
    n = np.arange(44100)
    y = r.process(np.sin(2 * np.pi * 1000 * n / 44100).astype(np.float32))
    assert abs(len(y) - 12000) < 50
    assert abs(_peak_hz(y[500:], 12000) - 1000) < 2


def _iq_tone(fs, f, secs=0.5, am=None):
    n = np.arange(int(fs * secs))
    env = 1.0 if am is None else 1 + 0.5 * np.sin(2 * np.pi * am * n / fs)
    return (0.5 * env * np.exp(2j * np.pi * f * n / fs)).astype(np.complex64)


def test_demod_modes():
    fs = 192000
    d = Demodulator(fs)
    d.configure(mode="AM", bw=6000, offset=20000)
    _, a = d.process(_iq_tone(fs, 20000, am=1000))
    assert abs(_peak_hz(a[4000:], d.fs_audio) - 1000) < 5
    d = Demodulator(fs)
    d.configure(mode="USB", bw=2800, offset=-30000)
    raw, _ = d.process(_iq_tone(fs, -30000 + 1500))
    assert abs(_peak_hz(raw[4000:], d.fs_audio) - 1500) < 5
    d = Demodulator(fs)
    d.configure(mode="LSB", bw=2800, offset=-30000)
    raw, _ = d.process(_iq_tone(fs, -30000 - 1200))
    assert abs(_peak_hz(raw[4000:], d.fs_audio) - 1200) < 5
    d = Demodulator(fs)
    d.configure(mode="CW", bw=300, offset=10000, cw_pitch=1000)
    raw, _ = d.process(_iq_tone(fs, 10000))
    assert abs(_peak_hz(raw[4000:], d.fs_audio) - 1000) < 5
    d = Demodulator(fs)
    d.configure(mode="NFM", bw=12000, offset=0)
    n = np.arange(fs // 2)
    phase = 2 * np.pi * 2500 / 400 * np.sin(2 * np.pi * 400 * n / fs)   # 2.5 kHz dev, 400 Hz tone
    raw, _ = d.process(np.exp(1j * phase).astype(np.complex64))
    assert abs(_peak_hz(raw[4000:], d.fs_audio) - 400) < 5


def _wfm_iq(fs, f_off, f_audio, dev=75000.0, secs=0.6):
    n = np.arange(int(fs * secs))
    phase = 2 * np.pi * f_off * n / fs + dev / f_audio * np.sin(2 * np.pi * f_audio * n / fs)
    return (0.5 * np.exp(1j * phase)).astype(np.complex64)


def test_wfm_demod():
    for fs in (768000, 384000, 256000, 192000):
        d = Demodulator(fs)
        d.configure(mode="WFM", bw=200000, offset=50000, agc=False)
        blocks = np.array_split(_wfm_iq(fs, 50000, 1000), 7)      # also checks streaming continuity
        raw = np.concatenate([d.process(b)[0] for b in blocks])
        assert abs(d.fs_audio - 48000) < 1
        assert abs(_peak_hz(raw[4000:], d.fs_audio) - 1000) < 5
        amp = raw[4000:].max()
        # 1 kHz is ~0.4 dB below the 75 us de-emphasis corner region: roughly 0.9 of full scale
        assert 0.8 < amp < 1.05, (fs, amp)
    # de-emphasis: a 10 kHz tone must come out clearly weaker than a 1 kHz tone
    d = Demodulator(768000)
    d.configure(mode="WFM", bw=200000, offset=0, agc=False)
    hi = d.process(_wfm_iq(768000, 0, 10000, dev=15000.0))[0][4000:].max()
    d = Demodulator(768000)
    d.configure(mode="WFM", bw=200000, offset=0, agc=False)
    lo = d.process(_wfm_iq(768000, 0, 1000, dev=15000.0))[0][4000:].max()
    assert hi < 0.35 * lo


def test_wfm_mode_switch():
    fs = 768000
    d = Demodulator(fs)
    d.configure(mode="WFM", bw=200000, offset=0)
    d.process(_wfm_iq(fs, 0, 1000, secs=0.2))
    d.configure(mode="AM", bw=6000, offset=20000)
    _, a = d.process(_iq_tone(fs, 20000, am=1000))
    assert abs(_peak_hz(a[4000:], d.fs_audio) - 1000) < 5
    d.configure(mode="WFM", bw=200000, offset=0)
    raw, _ = d.process(_wfm_iq(fs, 0, 1000))
    assert abs(_peak_hz(raw[4000:], d.fs_audio) - 1000) < 5


def test_spectrogram_peak():
    fs = 768000
    s = Spectrogram(fs, 8192, True, rows_per_sec=10)
    rows = s.process(_iq_tone(fs, 123456, secs=0.3))
    assert rows
    assert abs(s.freqs[np.argmax(rows[-1])] - 123456) < s.df


def test_wwvb_decode():
    start = dt.datetime(2026, 10, 31, 14, 20, 23, tzinfo=UTC)
    audio = testsignals.wwvb_audio(start, 4 * 60, tone=987.0, snr_db=10)
    frames, events = _feed(WWVBDecoder, audio, start.timestamp())
    got = [f["utc"] for f in frames]
    want = [dt.datetime(2026, 10, 31, 14, m, tzinfo=UTC) for m in (21, 22, 23)]
    assert got == want, (got, [e for e in events if e[0] == "status"])
    assert all(abs(f["clock_err"]) < 0.1 for f in frames)
    assert frames[0]["dut1"] == -0.2 and frames[0]["doy"] == 304


def test_wwv_decode_with_hole():
    start = dt.datetime(2026, 2, 28, 23, 57, 41, tzinfo=UTC)
    audio = testsignals.wwv_audio(start, 4 * 60, snr_db=10)
    # PC clock deliberately wrong so the hole is the only fast-sync clue
    frames, events = _feed(WWVDecoder, audio, start.timestamp(), clock_offset=100.0)
    got = [f["utc"] for f in frames]
    want = [dt.datetime(2026, 2, 28, 23, 58, tzinfo=UTC), dt.datetime(2026, 2, 28, 23, 59, tzinfo=UTC),
            dt.datetime(2026, 3, 1, 0, 0, tzinfo=UTC)]
    assert got == want, (got, [e for e in events if e[0] == "status"])


def test_wwv_decode_without_hole_needs_two_frames():
    start = dt.datetime(2026, 7, 4, 12, 0, 5, tzinfo=UTC)
    audio = testsignals.wwv_audio(start, 4 * 60, snr_db=10, hole=False)
    frames, _ = _feed(WWVDecoder, audio, start.timestamp(), clock_offset=100.0)
    assert [f["utc"].minute for f in frames] == [2, 3]


def test_wwv_decode_pc_clock_assist():
    start = dt.datetime(2026, 7, 4, 12, 0, 5, tzinfo=UTC)
    audio = testsignals.wwv_audio(start, 3 * 60, snr_db=10, hole=False)
    frames, _ = _feed(WWVDecoder, audio, start.timestamp())
    assert [f["utc"].minute for f in frames] == [1, 2]
    assert abs(frames[0]["clock_err"]) < 0.1


def _wspr_mix(parts, seed=0):
    from sdrspec.decoders import wspr_native as W
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, 114 * 12000)
    for sym, f, snr, start, drift in parts:
        amp = np.sqrt(2 * 10 ** (snr / 10) * 2500 / 6000)
        x += W.synthesize(sym, f, start=start, total=114, amp=amp, drift=drift)
    return x


def test_wspr_hash_reference_vectors():
    from sdrspec.decoders.wspr_native import hashlittle
    s = b"Four score and seven years ago"
    assert (hashlittle(b"", 0), hashlittle(s, 0), hashlittle(s, 1)) == (0xDEADBEEF, 0x17770551, 0xCD628161)


def test_wspr_native_decode():
    from sdrspec.decoders import wspr_native as W
    x = _wspr_mix([(W.encode("K1ABC", "FN42", 37), 1480.0, -22, 1.0, 0.0),
                   (W.encode("W1XYZ", "EM10", 30), 1543.3, -26, 1.6, 1.5)])
    spots = W.decode(x, 14.0956e6)
    assert [s["message"] for s in spots] == ["K1ABC FN42 37", "W1XYZ EM10 30"]
    assert abs(spots[0]["freq_mhz"] - (14.0956e6 + 1480) / 1e6) < 0.5e-6
    assert abs(spots[0]["snr"] + 22) <= 2 and abs(spots[0]["dt"]) <= 0.2


def test_wspr_type3_uses_hash_table():
    from sdrspec.decoders import wspr_native as W
    hashes = {}
    W.decode(_wspr_mix([(W.encode("K1ABC", "FN42", 37), 1500.0, -15, 1.0, 0.0)]), hashes=hashes)
    spots = W.decode(_wspr_mix([(W.encode_type3("K1ABC", "FN42AB", 37), 1500.0, -15, 1.0, 0.0)], 1),
                     hashes=hashes)
    assert [s["message"] for s in spots] == ["<K1ABC> FN42AB 37"]


def test_wspr_noise_gives_nothing():
    from sdrspec.decoders import wspr_native as W
    assert W.decode(np.random.default_rng(4).normal(0, 1, 114 * 12000)) == []


CW_TEXT = "VVV CQ CQ DE K1ABC K1ABC PSE K = UR RST 599 QTH BOSTON, NAME JOE? 73 <SK>"


def _cw_decode(x, fs=12000, **kw):
    from sdrspec.decoders import CWDecoder
    out = []
    d = CWDecoder(lambda k, p: out.append(p) if k == "text" else None, fs, **kw)
    for i in range(0, len(x), 600):
        d.feed(x[i:i + 600], (i + 600) / fs)
    d.flush()
    return " ".join("".join(out).split())


def test_cw_speeds_and_pitches():
    for wpm, pitch in ((12, 700), (25, 550), (40, 900)):
        got = _cw_decode(testsignals.cw_audio(CW_TEXT, wpm, pitch, snr_db=10))
        assert got.endswith(CW_TEXT[7:]), (wpm, pitch, got)    # first word or two = speed/pitch lock


def test_cw_noisy_and_hand_sent():
    got = _cw_decode(testsignals.cw_audio(CW_TEXT, 22, 650, snr_db=6, jitter=0.12, seed=7))
    words = CW_TEXT.split()[1:]
    ok = sum(w in got.split() for w in words)
    assert ok >= len(words) - 2, got


def test_cw_noise_only_is_squelched():
    x = np.random.default_rng(3).normal(0, 0.1, 12000 * 20).astype(np.float32)
    assert _cw_decode(x).count("*") + len(_cw_decode(x).replace(" ", "")) <= 2


def test_cw_through_iq_demodulator():
    """Two CW stations 400 Hz apart in I/Q; the CW demod + decoder copies the tuned one."""
    from sdrspec.dsp import Demodulator, StreamResampler
    fs = 192000
    k1 = testsignals.cw_keying("VVV DE K1ABC K1ABC = TEST", 20, fs, lead=1.0)
    k2 = testsignals.cw_keying("EEEE TTTT EEEE TTTT EEEE TTTT", 28, fs, lead=1.3)
    n = len(k1)
    k2 = np.resize(k2, n)                                            # repeat interferer to full length
    t = np.arange(n) / fs
    rng = np.random.default_rng(1)
    iq = (0.1 * k1[:n] * np.exp(2j * np.pi * 25000 * t) + 0.1 * k2[:n] * np.exp(2j * np.pi * 25400 * t)
          + 0.01 * (rng.normal(size=n) + 1j * rng.normal(size=n))).astype(np.complex64)
    d = Demodulator(fs)
    d.configure(mode="CW", bw=300, offset=25000, cw_pitch=700)
    raw = np.concatenate([d.process(iq[i:i + 9600])[0] for i in range(0, n, 9600)])
    a12 = StreamResampler(d.fs_audio, 12000).process(raw)
    got = _cw_decode(a12)
    assert "DE K1ABC K1ABC = TEST" in got, got


def _run_decoder(dec, x, t0=0.0, fs=12000):
    ev = []
    d = dec(lambda k, p: ev.append((k, p)))
    for i in range(0, len(x), 600):
        d.feed(x[i:i + 600], t0 + (i + 600) / fs)
    d.flush()
    return ev


def test_lf_time_stations():
    from sdrspec.decoders.lftime import DCF77Decoder, JJYDecoder, MSFDecoder
    start = dt.datetime(2026, 12, 31, 23, 57, 37, tzinfo=UTC)
    want = [dt.datetime(2026, 12, 31, 23, 59, tzinfo=UTC), dt.datetime(2027, 1, 1, 0, 0, tzinfo=UTC)]
    for station, cls in (("dcf77", DCF77Decoder), ("msf", MSFDecoder), ("jjy", JJYDecoder)):
        x = testsignals.lf_time_audio(station, start, 4 * 60, tone=1013, snr_db=8)
        got = [p["utc"] for k, p in _run_decoder(cls, x, start.timestamp()) if k == "frame"]
        assert all(w in got for w in want), (station, got)


def test_rtty_speeds_shifts_polarity():
    from sdrspec.decoders.fsk import RTTYDecoder
    txt = "RYRYRYRY CQ CQ DE K1ABC K1ABC PSE K\nTEMP 12/-03 PRESS 1013.5 HPA = WIND 270/15KT"
    for kw, gen in ((dict(baud=45.45, shift=170), dict(reverse=True, snr_db=4)),
                    (dict(baud=50, shift=450), dict(center=1700))):
        x = testsignals.rtty_audio(txt, **kw, **gen)
        out = "".join(p for k, p in _run_decoder(lambda e: RTTYDecoder(e, **kw), x) if k == "text")
        assert out.endswith(txt[-60:]), (kw, out)


def test_navtex_message():
    from sdrspec.decoders.fsk import NavtexDecoder
    msg = "ZCZC FA01\nSECURITE. GALE WARNING NR 123 AREA 7: WIND SW 8, LOCALLY 9.\nNNNN"
    for gen in (dict(snr_db=5), dict(invert=True, center=1250)):
        ev = _run_decoder(NavtexDecoder, testsignals.navtex_audio(msg, **gen))
        assert "".join(p for k, p in ev if k == "text") == msg
        assert [p["station"] + p["number"] for k, p in ev if k == "message"] == ["F01"]
    noise = np.random.default_rng(1).normal(0, 0.1, 12000 * 15)
    assert not [p for k, p in _run_decoder(NavtexDecoder, noise) if k == "text"]


def test_wefax_alignment_and_slant():
    import tempfile
    from sdrspec.decoders.wefax import WefaxDecoder
    chart = testsignals.fax_test_chart()
    x = testsignals.wefax_audio(chart, ppm=120, snr_db=20)
    with tempfile.TemporaryDirectory() as out:
        ev = _run_decoder(lambda e: WefaxDecoder(e, outdir=out), x, 1.8e9)
    st = " | ".join(p for k, p in ev if k == "status")
    assert "slant correction +1" in st and "chart finished (stop tone)" in st, st
    lines = np.array([p for k, p in ev if k == "fax_line"]).astype(float) / 255
    best = max((np.corrcoef(lines[o:o + len(chart)].ravel(), chart.ravel())[0, 1], o)
               for o in range(0, len(lines) - len(chart)))
    assert best[0] > 0.9, best
    assert [p for k, p in ev if k == "fax_saved"]


def test_ft8_ldpc_structure_and_messages():
    from sdrspec.decoders import ft8 as F
    L = F.ldpc()
    assert L["H"].shape == (83, 174) and np.all(L["H"].sum(0) == 3)
    assert not np.any((L["H"].astype(int) @ L["G"].T.astype(int)) % 2)       # H * G^T = 0
    h = F.HashTable()
    for msg in ("CQ K1ABC FN42", "K1ABC W9XYZ -11", "W9XYZ K1ABC R-09", "K1ABC W9XYZ RR73",
                "CQ DX VK2ABC QF56", "TNX BOB 73 GL"):
        assert F.unpack77(F.pack77(msg), h)[0] == msg


def test_ft8_ft4_decode():
    from sdrspec.decoders import ft8 as F
    rng = np.random.default_rng(3)
    for proto, sigs in ((F.FT8, [("CQ K1ABC FN42", 600.0, -10, 0.5), ("K1ABC W9XYZ -11", 1210.0, -16, 0.8),
                                  ("CQ DX VK2ABC QF56", 2003.0, -19, 1.2)]),
                        (F.FT4, [("CQ K1ABC FN42", 700.0, -8, 0.5), ("W9XYZ K1ABC R-09", 1500.0, -14, 0.6)])):
        x = rng.normal(0, 1, int(proto.cycle * 12000))
        for msg, f0, snr, st in sigs:
            x += F.synthesize(F.message_tones(msg, proto), f0, proto, start=st,
                              amp=np.sqrt(2 * 10 ** (snr / 10) * 2500 / 6000))
        res = F.decode(x, proto, dial_hz=14.074e6)
        assert sorted(r["message"] for r in res) == sorted(m for m, *_ in sigs), (proto.name, res)
        r0 = [r for r in res if r["message"] == sigs[0][0]][0]
        assert abs(r0["audio_hz"] - sigs[0][1]) < proto.spacing and abs(r0["dt"] - (sigs[0][3] - 0.5)) < 0.1
    assert F.decode(np.random.default_rng(5).normal(0, 1, 180000)) == []


def test_parse_wsprd():
    out = "2310 -21  0.2  14.097062  0  K1ABC FN42 37 \n2310  -5 -1.1  14.097150 -1  W1XYZ EM10 30\n<DecodeFinished>\n"
    s = parse_wsprd_output(out)
    assert len(s) == 2 and s[0]["message"] == "K1ABC FN42 37" and s[1]["drift"] == -1


def test_wsprnet_query():
    from sdrspec import wsprnet as N
    spot = dict(utc="1420", snr=-21, dt=0.23, freq_mhz=14.097062, drift=-1, message="K1ABC FN42 37",
                date="261031", dial_hz=14.0956e6)
    q = N.spot_query(spot, "w1xyz", "fn31pr")
    assert q["rcall"] == "W1XYZ" and q["rgrid"] == "FN31PR" and q["rqrg"] == "14.097100"
    assert (q["tcall"], q["tgrid"], q["dbm"], q["sig"], q["dt"], q["drift"]) == ("K1ABC", "FN42", "37", "-21", "0.2", "-1")
    assert (q["date"], q["time"], q["tqrg"], q["mode"]) == ("261031", "1420", "14.097062", "2")
    for own in ("K1ABC", "k1abc/p", "PJ4/K1ABC"):                  # own signal is never reported
        assert N.spot_query(spot, own, "FN42") is None
    assert N.spot_query(dict(spot, message="<K1ABC> FN42AB 37"), "K1ABC", "FN42") is None
    assert N.spot_query(spot, "K1AB", "FN42") is not None
    assert N.parse_message("PJ4/K1ABC 37") == ("PJ4/K1ABC", "", 37)
    assert N.parse_message("<K1ABC> FN42AB 37") == ("K1ABC", "FN42AB", 37)
    assert N.parse_message("<...> FN42AB 37") is None and N.parse_message("garbage") is None
    assert N.valid_call("K1ABC") and N.valid_call("PJ4/K1ABC") and not N.valid_call("") and not N.valid_call("ABC")
    assert N.valid_grid("FN42") and N.valid_grid("fn42ab") and not N.valid_grid("ZZ99") and not N.valid_grid("FN4")


def test_wsprnet_uploader_batches_and_reports():
    import time
    from sdrspec import wsprnet as N
    urls, reports = [], []

    def fetch(url, timeout=20.0):
        urls.append(url)
        return "<html>1 out of 1 spot(s) added</html>"
    up = N.Uploader(lambda k, t: reports.append((k, t)), fetch=fetch)
    spot = dict(utc="1420", snr=-21, dt=0.2, freq_mhz=14.097062, drift=0, message="K1ABC FN42 37",
                date="261031", dial_hz=14.0956e6)
    for call in ("K1ABC", "W9XYZ"):
        up.submit(N.spot_query(dict(spot, message=f"{call} FN42 37"), "W1XYZ", "FN31"))
    for _ in range(100):
        if reports:
            break
        time.sleep(0.1)
    assert len(urls) == 2 and urls[0].startswith("http://wsprnet.org/post?function=wspr&rcall=W1XYZ")
    assert "tcall=W9XYZ" in urls[1]
    assert reports == [("status", "uploaded 2 spot(s) to wsprnet.org as W1XYZ FN31: 2 new")]


def test_wspr_band_hop_uses_dial_of_received_cycle():
    """With band hopping the dial moves on before a cycle is decoded: spots must carry the dial
    that was in use while the cycle was received, and a cycle with a mid-cycle change is skipped."""
    import time
    from sdrspec.decoders import wspr as WS
    from sdrspec.decoders import wspr_native as W
    fs, t0 = 12000, 1_800_000_000 // 120 * 120
    x = _wspr_mix([(W.encode("K1ABC", "FN42", 37), 1500.0, -10, 1.0, 0.0)])
    audio = np.concatenate((x, np.zeros(6 * fs, np.float32), x, np.zeros(8 * fs, np.float32)))
    dial = [14.0956e6]
    events = []
    d = WS.WsprDecoder(lambda k, p: events.append((k, p)), lambda: dial[0], fs)
    blk = 1200
    for i in range(0, len(audio), blk):
        t = t0 + i / fs
        if t >= t0 + 117.5:
            dial[0] = 7.0386e6           # hop 2.5 s before the even minute, as the GUI does
        if t >= t0 + 120 + 50:
            dial[0] = 3.5686e6           # ...and a change in the middle of the second cycle
        d.feed(audio[i:i + blk], t + blk / fs)
    d.join()
    spots = [p for k, p in events if k == "spot"]
    assert len(spots) == 1 and spots[0]["dial_hz"] == 14.0956e6, spots
    assert abs(spots[0]["freq_mhz"] - 14.0971) < 2e-6
    assert spots[0]["date"] == time.strftime("%y%m%d", time.gmtime(t0))
    assert any(k == "status" and "skipped" in p for k, p in events)
    from sdrspec import wsprnet as N
    assert N.spot_query(spots[0], "W1XYZ", "FN31")["rqrg"] == "14.097100"


class _FakeRadio:
    """Tunable I/Q source: fixed carriers at absolute frequencies plus noise."""
    is_complex, hardware_tuning, lossless, name = True, True, False, "fake"

    def __init__(self, fs, tones, center_hz=1e6):
        self.fs, self.tones, self.center_hz = float(fs), tones, float(center_hz)
        self.n, self._run, self.retunes = 0, False, []
        self.rng = np.random.default_rng(1)

    def set_center(self, hz):
        self.center_hz = float(hz)
        self.retunes.append(float(hz))

    def block(self, n=4096):
        t = (self.n + np.arange(n)) / self.fs
        self.n += n
        x = 1e-3 * (self.rng.normal(size=n) + 1j * self.rng.normal(size=n))
        for f, a in self.tones:
            if abs(f - self.center_hz) < self.fs / 2:
                x = x + a * np.exp(2j * np.pi * (f - self.center_hz) * t)
        return x.astype(np.complex64)

    def start(self, sink):
        import threading
        import time
        self._run = True

        def loop():
            while self._run:
                sink(self.block(), time.time())
                time.sleep(0.002)
        threading.Thread(target=loop, daemon=True).start()

    def stop(self):
        self._run = False

    def describe(self):
        return "fake radio"


def test_sweep_stitches_wide_spectrum():
    from sdrspec.scan import Sweep
    tones = [(150e3, 0.1), (1.234e6, 0.05), (2.9e6, 0.02)]
    radio = _FakeRadio(768e3, tones)
    sw = Sweep(radio.fs, 0.0, 3e6, nfft=4096, dwell_s=0.02, settle_s=0.01)
    assert sw.step == 576e3 and sw.nseg == 6 and sw.npoints == 6 * 3072
    y = np.full(sw.npoints, np.nan)
    while True:
        radio.set_center(sw.center)
        seg = None
        while seg is None:
            seg = sw.feed(radio.block())
        y[sw.idx * sw.kstep:(sw.idx + 1) * sw.kstep] = seg
        if not sw.advance():
            break
    f = sw.freqs()
    assert not np.isnan(y).any() and sw.sweep == 1
    for ft, a in tones:
        i = int(round((ft - sw.f_lo) / sw.df))
        assert abs(f[i - 3 + np.argmax(y[i - 3:i + 4])] - ft) <= sw.df
        assert abs(y[i - 3:i + 4].max() - 20 * np.log10(a)) < 1.5       # carrier power, dBFS
    assert np.sum(y > -45) < 40          # nothing else: no images or duplicated carriers at the seams


def test_engine_scan_retunes_and_restores():
    import time
    from sdrspec.engine import Engine
    radio = _FakeRadio(768e3, [(1.0e6, 0.1)], center_hz=7.0e6)
    e = Engine()
    e.start(radio)
    try:
        sw = e.start_scan(0.0, 2e6, nfft=1024, dwell_s=0.01, settle_s=0.01)
        e.set_center(7.1e6)              # retune requested mid-scan: applied when the scan ends
        segs, t_end = {}, time.time() + 20
        done = False
        while not done and time.time() < t_end:
            name, kind, p = e.events.get(timeout=20)
            if kind == "scan_seg":
                segs[p[2]] = p[3]
            done = kind == "scan_end"
        assert done and sorted(segs) == list(range(sw.nseg)) and e.scan is None
        y = np.concatenate([segs[i] for i in range(sw.nseg)])
        assert abs(sw.freqs()[np.argmax(y)] - 1.0e6) <= sw.df
        assert radio.center_hz == 7.1e6
    finally:
        e.stop()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
