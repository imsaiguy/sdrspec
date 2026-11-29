"""Qt GUI: live RF + audio waterfalls, tuning controls, decoder output."""
from __future__ import annotations

import datetime as dt
import math
import os
import sys
import time

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from . import sources, wsprnet
from .decoders import find_wsprd
from .hdradio import find_nrsc5
from .dsp import MODES
from .engine import Engine

pg.setConfigOptions(imageAxisOrder="row-major", antialias=False)


def _grid(plot):
    """Grid lines drawn opaque: pyqtgraph's translucent grid (showGrid alpha) costs ~100 ms per
    repaint on a high-DPI screen with fractional scaling, enough to starve the audio."""
    p = plot.getPlotItem() if hasattr(plot, "getPlotItem") else plot
    p.showGrid(x=True, y=True)
    for name in ("left", "bottom"):
        ax = p.getAxis(name)
        ax.setTickPen(pg.mkPen((62, 62, 62), width=1, cosmetic=True))
        ax.setStyle(tickAlpha=255, maxTickLevel=1)
        ax.setZValue(-1)          # pyqtgraph puts axes (and their grid) above the data; opaque lines would hide the trace

WSPR_BANDS = [("2200m", 136000), ("630m", 474200), ("160m", 1836600), ("80m", 3568600),
              ("60m", 5287200), ("40m", 7038600), ("30m", 10138700), ("20m", 14095600),
              ("17m", 18104600), ("15m", 21094600), ("12m", 24924600), ("10m", 28124600)]


FT8_DIALS = [("160m", 1840e3), ("80m", 3573e3), ("40m", 7074e3), ("30m", 10136e3), ("20m", 14074e3),
             ("17m", 18100e3), ("15m", 21074e3), ("12m", 24915e3), ("10m", 28074e3), ("6m", 50313e3)]
FT4_DIALS = [("80m", 3575e3), ("40m", 7047.5e3), ("30m", 10140e3), ("20m", 14080e3), ("17m", 18104e3),
             ("15m", 21140e3), ("12m", 24919e3), ("10m", 28180e3)]
FAX_STATIONS = [("NMF Boston", (4235.0, 6340.5, 9110.0, 12750.0)),
                ("NMG New Orleans", (4317.9, 8503.9, 12789.9, 17146.4)),
                ("NMC Pt. Reyes", (4346.0, 8682.0, 12786.0, 17151.2, 22527.0)),
                ("CFH Halifax", (4271.0, 6496.4, 10536.0, 13510.0)),
                ("DDH/DDK Hamburg", (3855.0, 7880.0, 13882.5)),
                # from the NOAA "Worldwide Marine Radiofacsimile Broadcast Schedules" list
                ("NOJ Kodiak", (2054.0, 4298.0, 8459.0, 12412.5)),
                ("KVM70 Honolulu", (9982.5, 11090.0, 16135.0)),
                ("VCO Sydney NS", (4416.0, 6915.1)),
                ("GYA Northwood", (2618.5, 4610.0, 8040.0, 11086.5)),
                ("SVJ4 Athens", (4481.0, 8105.0)),
                ("JMH Tokyo", (3622.5, 7795.0, 13988.5)),
                ("JSC Kyodo News", (4316.0, 8467.5, 12745.5, 16971.0, 17069.6, 22542.0)),
                ("HLL2 Seoul", (3585.0, 5857.5, 7433.5, 9165.0, 13570.0)),
                ("BMF Taipei", (4616.0, 8140.0, 13900.0, 18560.0)),
                ("VMC Charleville", (2628.0, 5100.0, 11030.0, 13920.0, 20469.0)),
                ("VMW Wiluna", (5755.0, 7535.0, 10555.0, 15615.0, 18060.0)),
                ("ZKLF Wellington", (3247.4, 5807.0, 9459.0, 13550.5, 16340.1)),
                ("CBV Valparaiso", (4228.0, 8677.0, 17146.4)),
                ("CBM Punta Arenas", (4322.0, 8696.0)),
                ("PWZ33 Rio de Janeiro", (12665.0, 16978.0)),
                ("ZSJ Cape Naval", (4014.0, 7508.0, 13538.0, 18238.0))]


def _ssb(dial, mode, decs, bw=2800, af=(200, 3000), **kw):
    return dict(center=dial - 30e3, tune=dial, mode=mode, bw=bw, decoders=decs, af_range=af, **kw)


def build_presets():
    """(group, label, settings).  'tune' is the dial / carrier frequency in Hz."""
    p = [("FM", f"FM broadcast {f / 1e6:g} MHz  (WFM, VHF - type any station in Tune)",
          dict(center=f + 50e3, tune=f, mode="WFM", bw=200000, decoders=[], af_range=(0, 16000),
               rf_span=350e3, sdrsharp=f"WFM, {f / 1e3:g} kHz, BW 200 kHz"))
         for f in (88.5e6,)]
    for f, hd in ((98.5e6, 1), (104.9e6, 0)):   # HD Radio stations: tune them and switch HD decoding on
        p.insert(0, ("FM", f"FM broadcast {f / 1e6:g} MHz  (WFM + HD Radio HD{hd + 1} digital)",
                     dict(center=f + 50e3, tune=f, mode="WFM", bw=200000, decoders=[], af_range=(0, 16000),
                          rf_span=350e3, hd=hd,
                          sdrsharp=f"WFM, {f / 1e3:g} kHz, BW 200 kHz (HD Radio not in SDR#)")))
    p.append(("Time", "WWVB 60 kHz  (CW, carrier -> 1 kHz tone)",
          dict(center=100e3, tune=60e3, mode="CW", bw=200, pitch=1000, decoders=["WWVB"],
               af_range=(700, 1300), sdrsharp="CW, 60.000 kHz (or USB 59.000 kHz), BW ~200 Hz, AGC off")))
    for f in (2.5e6, 5e6, 10e6, 15e6, 20e6, 25e6):
        p.append(("Time", f"WWV/WWVH {f / 1e6:g} MHz  (AM)",
                  dict(center=f - 30e3, tune=f, mode="AM", bw=8000, decoders=["WWV"], af_range=(0, 1200),
                       sdrsharp=f"AM, {f / 1e3:g} kHz, BW 8 kHz, AGC slow/off, low-cut filter off")))
    for name, f, dec in (("DCF77 77.5 kHz", 77.5e3, "DCF77"), ("MSF 60 kHz", 60e3, "MSF"),
                         ("JJY 40 kHz", 40e3, "JJY"), ("JJY 60 kHz", 60e3, "JJY")):
        p.append(("Time", f"{name}  (CW, carrier -> 1 kHz tone)",
                  dict(center=f + 40e3, tune=f, mode="CW", bw=200, pitch=1000, decoders=[dec],
                       af_range=(700, 1300), sdrsharp=f"CW, {f / 1e3:g} kHz, BW ~200 Hz, AGC off")))
    for band, f in FT8_DIALS:
        p.append(("FT8", f"FT8 {band}  {f / 1e3:g} kHz dial  (USB)",
                  _ssb(f, "USB", ["FT8"], sdrsharp=f"USB, {f / 1e3:g} kHz dial, BW 3 kHz")))
    for band, f in FT4_DIALS:
        p.append(("FT4", f"FT4 {band}  {f / 1e3:g} kHz dial  (USB)",
                  _ssb(f, "USB", ["FT4"], sdrsharp=f"USB, {f / 1e3:g} kHz dial, BW 3 kHz")))
    for band, f in WSPR_BANDS:
        p.append(("WSPR", f"WSPR {band}  {f / 1e3:.1f} kHz dial  (USB)",
                  _ssb(f, "USB", ["WSPR"], af=(1350, 1650), af_nfft=32768,
                       sdrsharp=f"USB, {f / 1e3:.1f} kHz dial, BW 2.8 kHz")))
    for band, f in (("80m", 3550e3), ("40m", 7030e3), ("30m", 10115e3), ("20m", 14050e3),
                    ("17m", 18080e3), ("15m", 21050e3)):
        p.append(("CW", f"CW {band}  {f / 1e3:.0f} kHz  (click a signal to tune)",
                  dict(center=f + 30e3, tune=f, mode="CW", bw=500, pitch=700, decoders=["CW"],
                       af_range=(300, 1100), sdrsharp=f"CW, ~{f / 1e3:.0f} kHz, BW 300-500 Hz")))
    p.append(("RTTY", "RTTY ham 20m  14080-14099 kHz  (USB, click to tune)",
              _ssb(14085e3, "USB", ["RTTY"], rtty=("45.45", "170"), sdrsharp="USB near 14.085 MHz")))
    p.append(("RTTY", "RTTY ham 40m  7040-7050 kHz  (USB, click to tune)",
              _ssb(7043e3, "USB", ["RTTY"], rtty=("45.45", "170"), sdrsharp="USB near 7.043 MHz")))
    for f in (147.3e3, 4583e3, 7646e3, 10100.8e3, 11039e3, 14467.3e3):
        p.append(("RTTY", f"RTTY DWD weather {f / 1e3:g} kHz  (50 Bd, 450 Hz)",
                  _ssb(f - 1500, "USB", ["RTTY"], rtty=("50", "450"),
                       sdrsharp=f"USB, dial {(f - 1500) / 1e3:g} kHz (signal at ~1.5 kHz audio)")))
    for f in (518e3, 490e3, 4209.5e3):
        p.append(("NAVTEX", f"NAVTEX {f / 1e3:g} kHz  (USB, dial -1 kHz)",
                  _ssb(f - 1000, "USB", ["NAVTEX"], af=(700, 1300),
                       sdrsharp=f"USB, dial {(f - 1000) / 1e3:g} kHz, BW 2.8 kHz")))
    for station, freqs in FAX_STATIONS:
        for fk in freqs:
            dial = fk * 1e3 - 1900
            p.append(("Fax", f"Fax {station}  {fk:g} kHz  (USB, dial -1.9 kHz)",
                      _ssb(dial, "USB", ["FAX"], af=(1300, 2500),
                           sdrsharp=f"USB, dial {dial / 1e3:g} kHz, BW 2.8 kHz, AGC slow")))
    return p


PRESETS = build_presets()
CMAPS = ["turbo", "inferno", "viridis", "magma", "plasma", "CET-L1", "CET-L8"]


def _cmap(name):
    try:
        return pg.colormap.get(name)
    except Exception:
        return pg.colormap.get("viridis")


class WaterfallView(QtWidgets.QWidget):
    """Spectrum trace on top, scrolling waterfall below; newest line at top."""
    clicked = QtCore.Signal(float)
    MAX_COLS = 2048
    MIN_REDRAW_S = 0.08               # at most 12.5 redraws/s; at 25 lines/s each redraw adds 2 lines

    def __init__(self, title, units="kHz", history=400, parent=None):
        super().__init__(parent)
        self.units, self.scale, self.history = units, (1e3 if units == "kHz" else 1.0), history
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.glw = pg.GraphicsLayoutWidget()
        lay.addWidget(self.glw)
        self.spec = self.glw.addPlot(row=0, col=0, title=title)
        _grid(self.spec)
        self.spec.setLabel("left", "dB")
        self.curve = self.spec.plot(pen=pg.mkPen("#ffd54f", width=1))
        self.wf = self.glw.addPlot(row=1, col=0)
        self.wf.setLabel("bottom", f"Frequency ({units})")
        self.wf.setLabel("left", "s ago")
        self.wf.setXLink(self.spec)
        self.wf.setMouseEnabled(y=False)
        self.img = pg.ImageItem(autoDownsample=True)
        self.wf.addItem(self.img)
        self.glw.ci.layout.setRowStretchFactor(0, 1)
        self.glw.ci.layout.setRowStretchFactor(1, 3)
        self.lines, self.regions = [], []
        for p in (self.spec, self.wf):
            reg = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(255, 255, 255, 35),
                                      pen=pg.mkPen(255, 255, 255, 80))
            ln = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ff5252", width=1))
            p.addItem(reg)
            p.addItem(ln)
            reg.hide()
            ln.hide()
            self.regions.append(reg)
            self.lines.append(ln)
        self.buf, self.key, self.w = None, None, 0
        self.levels, self.auto, self.range_db = [-120.0, -60.0], True, 60.0
        self.rows_per_sec = 15.0
        self.latest = None
        self.last_t = None
        self.dirty = False
        self.next_draw = 0.0
        self.pending_xrange = None
        self.set_colormap("turbo")
        self.glw.scene().sigMouseClicked.connect(self._on_click)

    def set_colormap(self, name):
        self.cmap_name = name
        self.img.setLookupTable(_cmap(name).getLookupTable(nPts=256))

    def set_rows_per_sec(self, r):
        if r != self.rows_per_sec:
            self.rows_per_sec = r
            self.key = None

    def set_history(self, n):
        n = int(n)
        if n != self.history:
            self.history = n
            self.key = None

    def time_unit(self):
        """(divisor, label) for the waterfall's time axis."""
        span = self.history / self.rows_per_sec
        return (3600.0, "h ago") if span > 3 * 3600 else (60.0, "min ago") if span > 300 else (1.0, "s ago")

    def set_xrange(self, lo_hz, hi_hz):
        self.pending_xrange = (lo_hz / self.scale, hi_hz / self.scale)
        if self.buf is not None:
            self.spec.setXRange(*self.pending_xrange, padding=0)
            self.pending_xrange = None

    def set_tuning(self, f_hz, lo_hz=None, hi_hz=None):
        for ln, reg in zip(self.lines, self.regions):
            if f_hz is None:
                ln.hide()
                reg.hide()
                continue
            ln.setValue(f_hz / self.scale)
            ln.show()
            if lo_hz is not None:
                reg.setRegion((lo_hz / self.scale, hi_hz / self.scale))
                reg.show()

    def add_row(self, f0, df, row, t=None):
        key = (len(row), f0, df, self.rows_per_sec, self.history)
        if key != self.key:
            self._reset(f0, df, len(row), key)
        r = row if self.factor == 1 else row[:self.ncols * self.factor].reshape(self.ncols, self.factor).max(1)
        self.buf[self.w] = r
        self.w = (self.w + 1) % self.history
        self.filled = min(self.history, self.filled + 1)
        self.latest = r
        self.last_t = t if t is not None else time.time()
        self.dirty = True
        if self.auto:
            # noise floor from the visible part of the spectrum only
            x_lo, x_hi = self.spec.viewRange()[0]
            vis = r[(self.xs >= x_lo) & (self.xs <= x_hi)]
            floor = float(np.percentile(vis if len(vis) > 8 else r, 30))
            target = (floor - 6.0, floor - 6.0 + self.range_db)
            self.levels = [0.85 * a + 0.15 * b for a, b in zip(self.levels, target)]

    def _reset(self, f0, df, n, key):
        self.key = key
        self.factor = max(1, math.ceil(n / self.MAX_COLS))
        self.ncols = n // self.factor
        self.dx = df * self.factor / self.scale
        self.x0 = (f0 + (self.factor - 1) / 2 * df) / self.scale
        self.buf = np.full((self.history, self.ncols), np.nan, np.float32)
        self.w = self.filled = 0
        self.xs = self.x0 + np.arange(self.ncols) * self.dx
        if self.pending_xrange:
            self.spec.setXRange(*self.pending_xrange, padding=0)
            self.pending_xrange = None
        else:
            self.spec.setXRange(self.xs[0], self.xs[-1], padding=0)
        div, label = self.time_unit()
        self.wf.setLabel("left", label)
        self.wf.setYRange(-self.history / self.rows_per_sec / div, 0, padding=0)

    def clear(self):
        """Forget the waterfall history; new lines start again from the top."""
        if self.buf is None:
            return
        self.buf.fill(np.nan)
        self.w = self.filled = 0
        self.latest = None
        self.dirty = False
        self.img.clear()
        self.curve.clear()

    def ordered(self):
        img = np.concatenate((self.buf[self.w:], self.buf[:self.w]))
        return np.where(np.isnan(img), self.levels[0], img) if self.filled < self.history else img

    def refresh(self):
        if not self.dirty or self.buf is None:
            return
        now = time.monotonic()
        if now < self.next_draw:      # every line is kept; redraws are capped (2/s for big histories)
            return
        self.next_draw = now + (0.5 if self.buf.size > 4e6 else self.MIN_REDRAW_S)
        self.dirty = False
        self.img.setImage(self.ordered(), autoLevels=False, levels=self.levels)
        div, _ = self.time_unit()
        span = self.history / self.rows_per_sec / div
        self.img.setRect(QtCore.QRectF(self.x0 - self.dx / 2, -span, self.ncols * self.dx, span))
        self.curve.setData(self.xs, self.latest)

    def _on_click(self, ev):
        if ev.button() != QtCore.Qt.MouseButton.LeftButton or ev.double():
            return
        pos = ev.scenePos()
        for p in (self.spec, self.wf):
            if p.vb.sceneBoundingRect().contains(pos):
                self.clicked.emit(p.vb.mapSceneToView(pos).x() * self.scale)
                return

    def save_png(self, path, title):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        if self.buf is None or not self.filled:
            raise RuntimeError("nothing to save yet")
        import matplotlib
        import matplotlib.dates as mdates
        img = self.ordered()[-self.filled:]
        span = self.filled / self.rows_per_sec
        fig = Figure(figsize=(12, 7 if span < 3600 else 10), dpi=110)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        x_lo, x_hi = self.spec.viewRange()[0]
        cmap = self.cmap_name if self.cmap_name in matplotlib.colormaps else "turbo"
        # time axis in UTC: the newest line was received at last_t
        t1 = dt.datetime.fromtimestamp(self.last_t, dt.timezone.utc).replace(tzinfo=None)
        t0 = t1 - dt.timedelta(seconds=span)
        im = ax.imshow(img, aspect="auto", origin="lower", cmap=cmap,
                       extent=(self.x0 - self.dx / 2, self.x0 + (self.ncols - 0.5) * self.dx,
                               mdates.date2num(t0), mdates.date2num(t1)),
                       vmin=self.levels[0], vmax=self.levels[1], interpolation="nearest")
        loc = mdates.AutoDateLocator()
        ax.yaxis.set_major_locator(loc)
        ax.yaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel(f"Frequency ({self.units})")
        ax.set_ylabel("UTC")
        ax.set_title(f"{title}   {t0:%Y-%m-%d %H:%M:%S} - {t1:%Y-%m-%d %H:%M:%S} UTC   "
                     f"({span / 3600:.2f} h, {self.rows_per_sec:g} lines/s)", fontsize=9)
        fig.colorbar(im, ax=ax, label="dB")
        fig.tight_layout()
        fig.savefig(path)


ENBW_DB = 3.01      # Blackman-Harris noise bandwidth (2.0 bins): summed bins overstate power by this


def band_level(f0, df, row, lo_hz, hi_hz):
    """(signal, noise) in dB: total power between lo_hz and hi_hz in a spectrogram row, and the
    typical noise floor of the row scaled to the same bandwidth."""
    n = len(row)
    i0, i1 = max(0, math.ceil((lo_hz - f0) / df)), min(n - 1, math.floor((hi_hz - f0) / df))
    if i1 < i0:
        return None
    nb = i1 - i0 + 1
    sig = 10 * math.log10(float(np.sum(10.0 ** (row[i0:i1 + 1].astype(np.float64) / 10))) + 1e-30) - ENBW_DB
    core = row[n // 10:n - n // 10]          # skip the receiver's filter roll-off at the edges
    noise = float(np.percentile(core, 20)) + 10 * math.log10(nb) - ENBW_DB
    return sig, noise


class LevelView(QtWidgets.QWidget):
    """Signal strength in the demodulator passband against UTC time (one point per waterfall line)."""
    MAX_POINTS = 2_000_000
    S9_DBM = -73.0          # HF S-meter: S9 = -73 dBm (50 uV), 6 dB per S unit

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        row = QtWidgets.QHBoxLayout()
        self.lbl = QtWidgets.QLabel("Signal level: -")
        self.lbl.setFont(QtGui.QFont("Consolas", 10))
        row.addWidget(self.lbl, 1)
        row.addWidget(QtWidgets.QLabel("cal"))
        self.sp_cal = _spin(-200, 200, 0, 1, 1, " dB")
        self.sp_cal.setToolTip("Added to every reading. Set it so a known signal reads its true level in dBm\n"
                               "(e.g. a signal generator), then the S-meter lines are meaningful.")
        row.addWidget(self.sp_cal)
        self.chk_s = QtWidgets.QCheckBox("S-units")
        self.chk_s.setToolTip("Draw S1..S9+40 lines (S9 = -73 dBm). Needs the cal offset set to be accurate.")
        row.addWidget(self.chk_s)
        self.chk_noise = QtWidgets.QCheckBox("noise")
        self.chk_noise.setChecked(True)
        row.addWidget(self.chk_noise)
        for text, fn in (("Clear", self.clear), ("Save PNG", self._ask_png), ("Save CSV", self._ask_csv)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom", utcOffset=0)})
        _grid(self.plot)
        self.plot.setLabel("left", "dB")
        self.plot.setLabel("bottom", "UTC")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        lay.addWidget(self.plot, 1)
        self.noise_curve = self.plot.plot(pen=pg.mkPen("#9e9e9e", width=1))
        self.curve = self.plot.plot(pen=pg.mkPen("#ffd54f", width=1))
        self.s_lines = []
        for k, name in [(s, f"S{s}") for s in range(1, 10)] + [(9 + d / 6, f"S9+{d}") for d in (10, 20, 40)]:
            ln = pg.InfiniteLine(pos=self.S9_DBM + (k - 9) * 6, angle=0, pen=pg.mkPen(120, 200, 255, 90),
                                 label=name, labelOpts=dict(position=0.02, color=(120, 200, 255)))
            ln.hide()
            self.plot.addItem(ln)
            self.s_lines.append(ln)
        self.sp_cal.valueChanged.connect(self._redraw)
        self.chk_s.toggled.connect(self._redraw)
        self.chk_noise.toggled.connect(self._redraw)
        self.t, self.sig, self.noise, self.freq = [], [], [], []
        self.dirty = False
        self.next_draw = 0.0
        self.csv = None

    def add(self, t, sig, noise, freq_hz):
        self.t.append(t)
        self.sig.append(sig)
        self.noise.append(noise)
        self.freq.append(freq_hz)
        if len(self.t) > self.MAX_POINTS:
            k = self.MAX_POINTS // 4
            del self.t[:k], self.sig[:k], self.noise[:k], self.freq[:k]
        cal = self.sp_cal.value()
        if self.csv:
            self.csv.write(f"{dt.datetime.fromtimestamp(t, dt.timezone.utc):%Y-%m-%d %H:%M:%S.%f}"[:-3]
                           + f",{t:.3f},{freq_hz / 1e3:.3f},{sig + cal:.2f},{noise + cal:.2f}\n")
            self.csv.flush()
        self.lbl.setText(f"Signal level: {sig + cal:7.1f} dB   noise {noise + cal:7.1f} dB   "
                         f"SNR {sig - noise:5.1f} dB" + (f"   {self.s_text(sig + cal)}" if self.chk_s.isChecked() else ""))
        self.dirty = True

    def s_text(self, dbm):
        s = 9 + (dbm - self.S9_DBM) / 6
        return f"S9+{dbm - self.S9_DBM:.0f}" if s > 9 else f"S{max(0, round(s))}"

    def clear(self):
        self.t, self.sig, self.noise, self.freq = [], [], [], []
        self.curve.clear()
        self.noise_curve.clear()

    def _redraw(self):
        self.dirty = True
        self.next_draw = 0.0
        self.refresh()

    def refresh(self):
        if not self.dirty or not self.t:
            return
        now = time.monotonic()
        if now < self.next_draw:
            return
        self.next_draw = now + (1.0 if len(self.t) > 50_000 else 0.1)
        self.dirty = False
        cal = self.sp_cal.value()
        t = np.asarray(self.t)
        self.curve.setData(t, np.asarray(self.sig) + cal)
        if self.chk_noise.isChecked():
            self.noise_curve.setData(t, np.asarray(self.noise) + cal)
        else:
            self.noise_curve.clear()
        for ln in self.s_lines:
            ln.setVisible(self.chk_s.isChecked())
        self.plot.setLabel("left", "dBm" if cal else "dB (uncalibrated)")

    def open_csv(self, path):
        self.close_csv()
        new = not os.path.exists(path)
        self.csv = open(path, "a", encoding="ascii", newline="")
        if new:
            self.csv.write("utc,unix_time,tune_khz,level_db,noise_db\n")

    def close_csv(self):
        if self.csv:
            self.csv.close()
            self.csv = None

    def save_csv(self, path):
        cal = self.sp_cal.value()
        with open(path, "w", encoding="ascii", newline="") as f:
            f.write("utc,unix_time,tune_khz,level_db,noise_db\n")
            for t, s, n, fr in zip(self.t, self.sig, self.noise, self.freq):
                f.write(f"{dt.datetime.fromtimestamp(t, dt.timezone.utc):%Y-%m-%d %H:%M:%S},"
                        f"{t:.3f},{fr / 1e3:.3f},{s + cal:.2f},{n + cal:.2f}\n")

    def save_png(self, path, title=""):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        import matplotlib.dates as mdates
        if not self.t:
            raise RuntimeError("no level data yet")
        cal = self.sp_cal.value()
        when = [dt.datetime.fromtimestamp(t, dt.timezone.utc).replace(tzinfo=None) for t in self.t]
        fig = Figure(figsize=(14, 5), dpi=110)
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        if self.chk_noise.isChecked():
            ax.plot(when, np.asarray(self.noise) + cal, color="0.6", lw=0.7, label="noise floor (same BW)")
        ax.plot(when, np.asarray(self.sig) + cal, color="#d84315", lw=0.8, label="signal in passband")
        if self.chk_s.isChecked():
            for k in list(range(1, 10)) + [9 + 10 / 6, 9 + 20 / 6, 9 + 40 / 6]:
                y = self.S9_DBM + (k - 9) * 6
                ax.axhline(y, color="#64b5f6", lw=0.5, alpha=0.6)
                ax.text(when[0], y, f" {self.s_text(y + 0.01)}", color="#1e88e5", fontsize=7, va="bottom")
        loc = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.grid(alpha=0.3)
        ax.set_xlabel("UTC")
        ax.set_ylabel("dBm" if cal else "dB (uncalibrated)")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"{title}   {when[0]:%Y-%m-%d %H:%M} - {when[-1]:%Y-%m-%d %H:%M} UTC", fontsize=9)
        fig.tight_layout()
        fig.savefig(path)

    def _ask_png(self):
        default = os.path.join(os.path.expanduser("~"), time.strftime("level_%Y%m%d_%H%M%SZ.png", time.gmtime()))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save level plot", default, "PNG (*.png)")
        if path:
            try:
                self.save_png(path, "Signal level")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Save PNG", str(e))

    def _ask_csv(self):
        default = os.path.join(os.path.expanduser("~"), time.strftime("level_%Y%m%d_%H%M%SZ.csv", time.gmtime()))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save level data", default, "CSV (*.csv)")
        if path:
            self.save_csv(path)


class ScanWindow(QtWidgets.QWidget):
    """Wide-band scan: the receiver is stepped across a range and the captures are stitched
    into one spectrum much wider than the sample rate."""
    tune = QtCore.Signal(float)
    MAX_POINTS = 6_000_000

    def __init__(self, engine, logline, parent=None):
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("sdrspec - wide scan (stitched spectrum)")
        self.resize(1300, 600)
        self.engine, self.logline = engine, logline
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.sp_lo = _spin(0, 2_000_000, 0, 1, 100, " kHz")
        self.sp_hi = _spin(0, 2_000_000, 30_000, 1, 100, " kHz")
        self.cmb_nfft = QtWidgets.QComboBox()
        self.cmb_nfft.addItems([str(1 << k) for k in range(9, 17)])
        self.cmb_nfft.setCurrentText("4096")
        self.cmb_nfft.setToolTip("FFT size per capture: bin width = sample rate / FFT size\n"
                                 "(768 kS/s, 4096 -> 187.5 Hz per point).")
        self.sp_dwell = _spin(10, 10000, 100, 0, 50, " ms")
        self.sp_dwell.setToolTip("Averaging time at each step. Longer = smoother noise floor, slower sweep.")
        self.chk_repeat = QtWidgets.QCheckBox("Repeat")
        self.chk_repeat.setToolTip("Keep sweeping until Stop is pressed")
        self.chk_peak = QtWidgets.QCheckBox("Peak hold")
        self.chk_peak.toggled.connect(self._redraw)
        self.btn = QtWidgets.QPushButton("Scan")
        self.btn.setCheckable(True)
        self.btn.setStyleSheet("QPushButton:checked { background: #2e7d32; color: white }")
        self.btn.toggled.connect(self._on_scan)
        for lbl, w in (("From", self.sp_lo), ("to", self.sp_hi), ("FFT", self.cmb_nfft),
                       ("dwell", self.sp_dwell)):
            row.addWidget(QtWidgets.QLabel(lbl))
            row.addWidget(w)
        for w in (self.chk_repeat, self.chk_peak, self.btn):
            row.addWidget(w)
        row.addStretch(1)
        for text, fn in (("Clear", self.clear), ("Save PNG", self._ask_png), ("Save CSV", self._ask_csv)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.lbl = QtWidgets.QLabel("Press Start in the main window (Airspy HF+ or SoapySDR source), then Scan. "
                                    "The waterfalls, audio and decoders pause during a scan. "
                                    "Click the plot to tune there.")
        self.lbl.setStyleSheet("color: gray")
        lay.addWidget(self.lbl)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Waterfall: one line per"))
        self.cmb_line = QtWidgets.QComboBox()
        self.cmb_line.addItem("sweep", 0.0)
        for s, name in ((10, "10 s"), (30, "30 s"), (60, "1 min"), (120, "2 min"), (300, "5 min"),
                        (600, "10 min"), (900, "15 min"), (1800, "30 min"), (3600, "1 hour")):
            self.cmb_line.addItem(name, float(s))
        self.cmb_line.setToolTip("'sweep' adds a line after every full pass. A longer interval averages all the\n"
                                 "passes made in that time into one line, so the waterfall can cover hours or\n"
                                 "days (tick Repeat). If a pass takes longer than the interval you get one line per pass.")
        row.addWidget(self.cmb_line)
        row.addWidget(QtWidgets.QLabel("keep"))
        self.sp_lines = _spin(50, 20000, 500, 0, 50, " lines")
        self.sp_lines.setToolTip("Lines kept on screen. Memory: lines x 2048 x 4 bytes (1440 lines = 12 MB).")
        row.addWidget(self.sp_lines)
        self.lbl_span = QtWidgets.QLabel("")
        row.addWidget(self.lbl_span)
        row.addWidget(QtWidgets.QLabel("range"))
        self.sp_range = _spin(10, 150, 70, 0, 5, " dB")
        row.addWidget(self.sp_range)
        row.addStretch(1)
        lay.addLayout(row)
        self.cmb_line.currentIndexChanged.connect(self._wf_reset)
        self.sp_lines.valueChanged.connect(self._wf_reset)
        self.sp_range.valueChanged.connect(self._wf_draw)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        lay.addWidget(split, 1)
        self.plot = pg.PlotWidget()
        _grid(self.plot)
        self.plot.setLabel("left", "dB")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        split.addWidget(self.plot)
        self.wf_plot = pg.PlotWidget()
        self.wf_plot.setLabel("bottom", "Frequency (MHz)")
        self.wf_plot.setLabel("left", "min ago")
        self.wf_plot.setXLink(self.plot)
        self.wf_plot.setMouseEnabled(y=False)
        self.wf_img = pg.ImageItem(autoDownsample=True)
        self.wf_plot.addItem(self.wf_img)
        split.addWidget(self.wf_plot)
        split.setSizes([300, 400])
        for p in (self.plot, self.wf_plot):
            p.getAxis("left").setWidth(60)          # same width, so the frequency axes line up
        self.wf_plot.scene().sigMouseClicked.connect(self._on_click)
        self.wf_buf = None              # ring of waterfall lines (dB), newest written at wf_w
        self.wf_levels = [-120.0, -50.0]
        self.set_colormap("turbo")
        self.sw = None
        self._wf_reset()
        self.peak_curve = self.plot.plot(pen=pg.mkPen("#ef5350", width=1), connect="finite")
        self.curve = self.plot.plot(pen=pg.mkPen("#ffd54f", width=1), connect="finite")
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.sw = None                  # geometry (scan.Sweep) of the data on screen
        self.x = self.y = self.peak = None
        self.done = 0                   # steps filled so far (left to right) in the first sweep
        self.t_last = None

    # -- control
    def _on_scan(self, on):
        if not on:
            self.engine.stop_scan()
            self.btn.setText("Scan")
            return
        try:
            lo, hi = self.sp_lo.value() * 1e3, self.sp_hi.value() * 1e3
            src = self.engine.source
            nfft = int(self.cmb_nfft.currentText())
            if src is not None and hi > lo and (hi - lo) / (src.fs / nfft) > self.MAX_POINTS:
                raise RuntimeError("too many points: use a smaller FFT size or a narrower range")
            sw = self.engine.start_scan(lo, hi, nfft, self.sp_dwell.value() / 1e3,
                                        repeat=self.chk_repeat.isChecked())
        except Exception as e:
            self.btn.blockSignals(True)
            self.btn.setChecked(False)
            self.btn.blockSignals(False)
            QtWidgets.QMessageBox.warning(self, "Wide scan", str(e))
            return
        self.btn.setText("Stop")
        if self.chk_repeat.isChecked():
            _keep_awake(True)           # long recordings: don't let the PC go to sleep
        self.lbl.setText(f"scanning {sw.f_lo / 1e6:.3f} - {sw.f_hi / 1e6:.3f} MHz: {sw.nseg} steps of "
                         f"{sw.step / 1e3:.0f} kHz, {sw.df:.1f} Hz/point, about "
                         f"{sw.seconds_per_sweep():.0f} s per sweep")

    def finished(self):
        """The engine ended the scan (sweep complete, or the receiver was stopped)."""
        self.btn.blockSignals(True)
        self.btn.setChecked(False)
        self.btn.blockSignals(False)
        self.btn.setText("Scan")
        if not getattr(self.parent(), "log_dir", None):     # main-window logging also keeps the PC awake
            _keep_awake(False)
        if self.sw is not None and self.t_last:
            self.lbl.setText(f"{self.sw.f_lo / 1e6:.3f} - {self.sw.f_hi / 1e6:.3f} MHz, {self.sw.df:.1f} Hz/point, "
                             f"{self.sw.npoints} points, finished "
                             f"{time.strftime('%H:%M:%S', time.gmtime(self.t_last))} UTC")

    # -- data
    def add_segment(self, sw, sweep, idx, seg, t):
        if sw is not self.sw:
            self.sw = sw
            self.x = sw.freqs() / 1e6
            self.y = np.full(sw.npoints, np.nan, np.float32)
            self.peak = np.full(sw.npoints, -np.inf, np.float32)
            self.done = 0
            self.plot.setXRange(self.x[0], self.x[-1], padding=0)
            self._wf_reset()
        a = idx * sw.kstep
        self.y[a:a + sw.kstep] = seg
        np.maximum(self.peak[a:a + sw.kstep], seg, out=self.peak[a:a + sw.kstep])
        self.done = max(self.done, idx + 1)
        self.t_last = t
        if self.btn.isChecked():
            self.lbl.setText(f"sweep {sweep + 1}, step {idx + 1}/{sw.nseg}   "
                             f"{(sw.f_lo + idx * sw.step) / 1e6:.3f} MHz")
        self._redraw()
        if idx == sw.nseg - 1 and not np.isnan(self.y).any():
            self._wf_sweep(t)

    # -- waterfall: one line per sweep, or the average of all sweeps in a longer interval
    def set_colormap(self, name):
        self.cmap_name = name
        self.wf_img.setLookupTable(_cmap(name).getLookupTable(nPts=256))

    def _wf_reset(self, *_):
        """Start the waterfall again (new scan range, line interval or history length)."""
        self.wf_hist = int(self.sp_lines.value())
        self.wf_buf, self.wf_w, self.wf_filled = None, 0, 0
        self.wf_acc, self.wf_n, self.wf_next = None, 0, None
        self.wf_dt, self.wf_last = None, None       # seconds per line (measured), time of the newest line
        self.wf_img.clear()
        self._wf_axis()

    def _wf_line_seconds(self):
        iv = self.cmb_line.currentData()
        est = self.sw.seconds_per_sweep() if self.sw is not None else 0.0
        return self.wf_dt or max(iv, est)

    def _wf_axis(self):
        span = self.wf_hist * self._wf_line_seconds()
        self.wf_div, label = (86400.0, "days ago") if span > 3 * 86400 else (3600.0, "h ago") if span > 3 * 3600 \
            else (60.0, "min ago") if span > 300 else (1.0, "s ago")
        self.wf_plot.setLabel("left", label)
        if span > 0:
            self.wf_plot.setYRange(-span / self.wf_div, 0, padding=0)
        self.lbl_span.setText("" if span <= 0 else f"= {span / 86400:.1f} days" if span >= 2 * 86400 else
                              f"= {span / 3600:.1f} h" if span >= 5400 else f"= {span / 60:.0f} min")

    def _wf_sweep(self, t):
        """A full pass is complete: add it to the line being averaged; finish the line when due."""
        sw = self.sw
        factor = max(1, math.ceil(sw.npoints / WaterfallView.MAX_COLS))
        ncols = sw.npoints // factor
        row = self.y[:ncols * factor].reshape(ncols, factor).max(1)
        if self.wf_buf is None or self.wf_buf.shape != (self.wf_hist, ncols):
            self.wf_buf = np.full((self.wf_hist, ncols), np.nan, np.float32)
            self.wf_t = np.zeros(self.wf_hist)
            self.wf_w = self.wf_filled = 0
            dx = self.x[1] - self.x[0]
            self.wf_x0, self.wf_dx = self.x[0] + (factor - 1) / 2 * dx, dx * factor   # centre of column 0
        p = 10.0 ** (row.astype(np.float64) / 10.0)
        self.wf_acc = p if self.wf_acc is None else self.wf_acc + p
        self.wf_n += 1
        iv = self.cmb_line.currentData()
        if iv > 0:
            if self.wf_next is None:
                self.wf_next = t - sw.seconds_per_sweep() + iv
            if t < self.wf_next:
                return
            self.wf_next = self.wf_next + iv if t < self.wf_next + iv else t + iv
        line = (10.0 * np.log10(self.wf_acc / self.wf_n)).astype(np.float32)
        self.wf_acc, self.wf_n = None, 0
        self.wf_buf[self.wf_w], self.wf_t[self.wf_w] = line, t
        self.wf_w = (self.wf_w + 1) % self.wf_hist
        self.wf_filled = min(self.wf_hist, self.wf_filled + 1)
        if self.wf_last is not None and 0 < t - self.wf_last < 20 * max(iv, sw.seconds_per_sweep()):
            d = t - self.wf_last
            self.wf_dt = d if self.wf_dt is None else 0.8 * self.wf_dt + 0.2 * d
        self.wf_last = t
        floor = float(np.percentile(line, 30))
        target = floor - 6.0
        self.wf_levels[0] = target if self.wf_filled == 1 else 0.7 * self.wf_levels[0] + 0.3 * target
        self._wf_draw()

    def _wf_ordered(self):
        return np.concatenate((self.wf_buf[self.wf_w:], self.wf_buf[:self.wf_w]))

    def _wf_draw(self, *_):
        if self.wf_buf is None or not self.wf_filled:
            return
        self._wf_axis()
        lo = self.wf_levels[0]
        img = self._wf_ordered()
        self.wf_img.setImage(np.where(np.isnan(img), lo, img), autoLevels=False,
                             levels=(lo, lo + self.sp_range.value()))
        span = self.wf_hist * self._wf_line_seconds() / self.wf_div
        self.wf_img.setRect(QtCore.QRectF(self.wf_x0 - self.wf_dx / 2, -span,
                                          self.wf_buf.shape[1] * self.wf_dx, span))

    def _redraw(self, *_):
        if self.sw is None or not self.done:
            return
        n = self.done * self.sw.kstep
        self.curve.setData(self.x[:n], self.y[:n])
        if self.chk_peak.isChecked():
            p = self.peak[:n]
            self.peak_curve.setData(self.x[:n], np.where(np.isneginf(p), np.nan, p))
        else:
            self.peak_curve.clear()

    def clear(self):
        if self.y is not None:
            self.y.fill(np.nan)
            self.peak.fill(-np.inf)
        self.done = 0
        self.curve.clear()
        self.peak_curve.clear()
        self._wf_reset()

    def _on_click(self, ev):
        if ev.button() != QtCore.Qt.MouseButton.LeftButton or ev.double() or self.sw is None:
            return
        for p in (self.plot, self.wf_plot):
            vb = p.getPlotItem().vb
            if p.scene() is self.sender() and vb.sceneBoundingRect().contains(ev.scenePos()):
                self.tune.emit(vb.mapSceneToView(ev.scenePos()).x() * 1e6)

    # -- saving
    def _data(self):
        if self.sw is None or not self.done:
            raise RuntimeError("no scan data yet")
        n = self.done * self.sw.kstep
        return self.x[:n], self.y[:n], self.peak[:n]

    def _title(self):
        when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(self.t_last))
        return f"Wide scan  {self.sw.df:.1f} Hz/point   {when}"

    def save_png(self, path):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        x, y, peak = self._data()
        wf = self.wf_buf is not None and self.wf_filled > 0
        fig = Figure(figsize=(16, 11 if wf else 6), dpi=110)
        FigureCanvasAgg(fig)
        if wf:
            import matplotlib
            import matplotlib.dates as mdates
            ax, axw = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=(1, 2)))
            img = self._wf_ordered()[-self.wf_filled:]
            t_new = self.wf_last
            t_old = t_new - self.wf_filled * self._wf_line_seconds()
            when = [mdates.date2num(dt.datetime.fromtimestamp(t, dt.timezone.utc).replace(tzinfo=None))
                    for t in (t_old, t_new)]
            lo = self.wf_levels[0]
            im = axw.imshow(img, aspect="auto", origin="lower", interpolation="nearest",
                            cmap=self.cmap_name if self.cmap_name in matplotlib.colormaps else "turbo",
                            extent=(self.wf_x0 - self.wf_dx / 2, self.wf_x0 + (img.shape[1] - 0.5) * self.wf_dx,
                                    when[0], when[1]), vmin=lo, vmax=lo + self.sp_range.value())
            loc = mdates.AutoDateLocator()
            axw.yaxis.set_major_locator(loc)
            axw.yaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            axw.set_ylabel(f"UTC   (one line per {self.cmb_line.currentText()})")
            axw.set_xlabel("Frequency (MHz)")
            fig.colorbar(im, ax=axw, label="dB", orientation="horizontal", pad=0.08, fraction=0.04, aspect=60)
        else:
            ax = fig.add_subplot(111)
            ax.set_xlabel("Frequency (MHz)")
        if self.chk_peak.isChecked():
            ax.plot(x, peak, color="#e53935", lw=0.5, label="peak hold")
        ax.plot(x, y, color="#1565c0", lw=0.5, label="last sweep")
        ax.set_xlim(*self.plot.getPlotItem().viewRange()[0])
        ax.grid(alpha=0.3)
        ax.set_ylabel("dB")
        ax.set_title(self._title(), fontsize=9)
        if self.chk_peak.isChecked():
            ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(path)

    def save_csv(self, path):
        x, y, peak = self._data()
        with open(path, "w", encoding="ascii", newline="") as f:
            f.write(f"# {self._title()}\nfreq_hz,level_db,peak_db\n")
            for fx, a, b in zip(x, y, peak):
                if not math.isnan(a):
                    f.write(f"{fx * 1e6:.1f},{a:.2f},{b:.2f}\n")

    def _ask(self, ext, fn):
        default = os.path.join(os.path.expanduser("~"), time.strftime(f"scan_%Y%m%d_%H%M%SZ.{ext}", time.gmtime()))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save scan", default, f"{ext.upper()} (*.{ext})")
        if path:
            try:
                fn(path)
                self.logline(f"saved {path}")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Save scan", str(e))

    def _ask_png(self):
        self._ask("png", self.save_png)

    def _ask_csv(self):
        self._ask("csv", self.save_csv)

    def closeEvent(self, ev):
        if self.btn.isChecked():
            self.btn.setChecked(False)
        super().closeEvent(ev)


def _time_survey_stations():
    """(label, preset settings) for WWVB and each WWV frequency."""
    out = []
    for grp, _name, p in PRESETS:
        if grp == "Time" and p["decoders"][0] in ("WWVB", "WWV"):
            f = p["tune"]
            out.append((f"{p['decoders'][0]} {f / 1e3:g} kHz" if f < 1e6 else
                        f"{p['decoders'][0]} {f / 1e6:g} MHz", p))
    return out


TIME_SURVEY = _time_survey_stations()
WSPR_HOP = {band: (f"WSPR {band}", p) for (band, _f), (_g, _n, p) in
            zip(WSPR_BANDS, [x for x in PRESETS if x[0] == "WSPR"])}
SURVEY_COLORS = ["#4fc3f7", "#ffb74d", "#81c784", "#e57373", "#ba68c8", "#fff176", "#bcaaa4"]


class SurveyWindow(QtWidgets.QWidget):
    """Time-station survey: the receiver visits WWVB and every WWV frequency in turn; the RF and
    audio strength measured on each visit is plotted for all stations on one pair of graphs."""
    toggled = QtCore.Signal(bool)

    def __init__(self, logline, parent=None):
        super().__init__(parent, QtCore.Qt.WindowType.Window)
        self.setWindowTitle("sdrspec - time-station survey (WWVB / WWV)")
        self.resize(1200, 700)
        self.logline = logline
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.chk = {}
        for (label, _p), color in zip(TIME_SURVEY, SURVEY_COLORS):
            c = QtWidgets.QCheckBox(label)
            c.setChecked(True)
            c.setStyleSheet(f"QCheckBox {{ color: {color}; font-weight: bold; background: #202020; padding: 2px }}")
            self.chk[label] = c
            row.addWidget(c)
        row.addStretch(1)
        lay.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Listen to each for"))
        self.sp_dwell = _spin(5, 3600, 60, 0, 10, " s")
        self.sp_dwell.setToolTip("A full time-code frame takes one minute, so allow 120 s or more\n"
                                 "if you want a decoded time from every station on every visit.")
        row.addWidget(self.sp_dwell)
        self.btn = QtWidgets.QPushButton("Start survey")
        self.btn.setCheckable(True)
        self.btn.setStyleSheet("QPushButton:checked { background: #2e7d32; color: white }")
        self.btn.toggled.connect(self._on_btn)
        row.addWidget(self.btn)
        self.chk_snr = QtWidgets.QCheckBox("RF as SNR")
        self.chk_snr.setToolTip("Plot the RF signal relative to the noise floor instead of its absolute level.\n"
                                "SNR compares bands fairly when the receiver's AGC changes gain between them.\n"
                                "Noise = the quiet parts of the spectrum around the station, scaled to the passband.")
        self.chk_snr.toggled.connect(self._redraw)
        row.addWidget(self.chk_snr)
        row.addStretch(1)
        for text, fn in (("Clear", self.clear), ("Save PNG", self._ask_png), ("Save CSV", self._ask_csv)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        lay.addLayout(row)
        self.lbl = QtWidgets.QLabel("Press Start in the main window (Airspy HF+ or SoapySDR source), then Start survey. "
                                    "Audio and the WWVB / WWV decoders keep running; one point is plotted per visit.")
        self.lbl.setStyleSheet("color: gray")
        lay.addWidget(self.lbl)
        self.plots, self.curves = [], {}
        for title in ("RF", "Audio"):
            p = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom", utcOffset=0)})
            _grid(p)
            lay.addWidget(p, 1)
            self.plots.append(p)
        self.plots[1].setXLink(self.plots[0])
        self.plots[1].setLabel("bottom", "UTC")
        self.plots[1].setLabel("left", "Audio level in passband (dBFS)")
        self.plots[0].addLegend(offset=(-10, 10))
        for (label, _p), color in zip(TIME_SURVEY, SURVEY_COLORS):
            kw = dict(pen=pg.mkPen(color, width=2), symbol="o", symbolSize=6, symbolBrush=color, symbolPen=None)
            self.curves[label] = (self.plots[0].plot(name=label, **kw), self.plots[1].plot(**kw))
        self.data = {label: dict(t=[], rf=[], noise=[], af=[]) for label, _p in TIME_SURVEY}
        self._redraw()

    def selected(self):
        return [(label, p) for label, p in TIME_SURVEY if self.chk[label].isChecked()]

    def _on_btn(self, on):
        self.btn.setText("Stop survey" if on else "Start survey")
        for c in self.chk.values():
            c.setEnabled(not on)
        self.sp_dwell.setEnabled(not on)
        self.toggled.emit(on)

    def set_running(self, on):
        """Called by the main window when it starts/stops the survey itself."""
        self.btn.blockSignals(True)
        self.btn.setChecked(on)
        self.btn.blockSignals(False)
        self.btn.setText("Stop survey" if on else "Start survey")
        for c in self.chk.values():
            c.setEnabled(not on)
        self.sp_dwell.setEnabled(not on)

    def add_point(self, label, t, rf, noise, af):
        d = self.data[label]
        d["t"].append(t)
        d["rf"].append(rf)
        d["noise"].append(noise)
        d["af"].append(af)
        self._redraw()

    def _rf(self, d):
        rf = np.asarray(d["rf"], float)
        return rf - np.asarray(d["noise"], float) if self.chk_snr.isChecked() else rf

    def _redraw(self, *_):
        snr = self.chk_snr.isChecked()
        self.plots[0].setLabel("left", "RF signal / noise (dB)" if snr else "RF level in passband (dB)")
        for label, (c_rf, c_af) in self.curves.items():
            d = self.data[label]
            t = np.asarray(d["t"], float)
            for curve, y in ((c_rf, self._rf(d)), (c_af, np.asarray(d["af"], float))):
                ok = np.isfinite(y)             # SNR is unknown for visits with no waterfall line
                curve.setData(t[ok], y[ok])

    def clear(self):
        for d in self.data.values():
            for v in d.values():
                v.clear()
        self._redraw()

    def save_png(self, path):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        import matplotlib.dates as mdates
        if not any(d["t"] for d in self.data.values()):
            raise RuntimeError("no survey data yet")
        snr = self.chk_snr.isChecked()
        fig = Figure(figsize=(14, 8), dpi=110)
        FigureCanvasAgg(fig)
        ax1, ax2 = fig.subplots(2, 1, sharex=True)
        colors = ["#0277bd", "#ef6c00", "#2e7d32", "#c62828", "#6a1b9a", "#9e9d24", "#5d4037"]
        for (label, _p), color in zip(TIME_SURVEY, colors):
            d = self.data[label]
            if not d["t"]:
                continue
            when = [dt.datetime.fromtimestamp(t, dt.timezone.utc).replace(tzinfo=None) for t in d["t"]]
            ax1.plot(when, self._rf(d), "o-", ms=3, lw=1, color=color, label=label)
            ax2.plot(when, d["af"], "o-", ms=3, lw=1, color=color, label=label)
        loc = mdates.AutoDateLocator()
        ax2.xaxis.set_major_locator(loc)
        ax2.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax1.set_ylabel("RF signal / noise (dB)" if snr else "RF level in passband (dB)")
        ax2.set_ylabel("Audio level in passband (dBFS)")
        ax2.set_xlabel("UTC")
        for ax in (ax1, ax2):
            ax.grid(alpha=0.3)
        ax1.legend(loc="upper left", fontsize=8, ncol=4)
        ax1.set_title("Time-station survey (WWVB / WWV), one point per visit", fontsize=10)
        fig.tight_layout()
        fig.savefig(path)

    def save_csv(self, path):
        rows = sorted((t, label, rf, n, af) for label, d in self.data.items()
                      for t, rf, n, af in zip(d["t"], d["rf"], d["noise"], d["af"]))
        if not rows:
            raise RuntimeError("no survey data yet")
        with open(path, "w", encoding="ascii", newline="") as f:
            f.write("utc,unix_time,station,rf_db,rf_noise_db,audio_dbfs\n")
            for t, label, rf, n, af in rows:
                f.write(f"{dt.datetime.fromtimestamp(t, dt.timezone.utc):%Y-%m-%d %H:%M:%S},{t:.1f},{label},"
                        f"{rf:.2f},{n:.2f},{af:.2f}\n")

    def _ask(self, ext, fn):
        default = os.path.join(os.path.expanduser("~"), time.strftime(f"timesurvey_%Y%m%d_%H%M%SZ.{ext}", time.gmtime()))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save survey", default, f"{ext.upper()} (*.{ext})")
        if path:
            try:
                fn(path)
                self.logline(f"saved {path}")
            except Exception as e:
                QtWidgets.QMessageBox.warning(self, "Save survey", str(e))

    def _ask_png(self):
        self._ask("png", self.save_png)

    def _ask_csv(self):
        self._ask("csv", self.save_csv)


def _keep_awake(on):
    """Stop Windows from sleeping during a long recording (the screen may still turn off)."""
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def _spin(lo, hi, val, dec=0, step=1.0, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)
    s.setAccelerated(True)
    return s


class SigIDWindow(QtWidgets.QWidget):
    """Small floating window for the Signal ID feature: the best guess, a ranking with confidence bars and
    the measured details (frequency, bandwidth, speed ...)."""
    closed = QtCore.Signal()
    ROWS = 6

    def __init__(self, parent=None):
        super().__init__(parent, QtCore.Qt.WindowType.Tool)
        self.setWindowTitle("Signal ID (best guess)")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(8, 8, 8, 8)
        self.lbl_best = QtWidgets.QLabel("")
        self.lbl_best.setWordWrap(True)
        self.lbl_best.setTextFormat(QtCore.Qt.TextFormat.RichText)
        v.addWidget(self.lbl_best)
        self.bars = []
        grid = QtWidgets.QGridLayout()
        grid.setColumnStretch(0, 1)
        for i in range(self.ROWS):
            name = QtWidgets.QLabel("")
            name.setMinimumWidth(190)
            bar = QtWidgets.QProgressBar()
            bar.setRange(0, 100)
            bar.setFixedWidth(110)
            bar.setFixedHeight(16)
            bar.setFormat("%v %")
            grid.addWidget(name, i, 0)
            grid.addWidget(bar, i, 1)
            self.bars.append((name, bar))
        v.addLayout(grid)
        self.lbl_info = QtWidgets.QLabel("")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.lbl_info.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        sa = QtWidgets.QScrollArea()
        sa.setWidgetResizable(True)
        sa.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        sa.setWidget(self.lbl_info)
        v.addWidget(sa, 1)
        note =QtWidgets.QLabel("A best guess from the shape of the signal only, nothing is decoded. "
                                "Military / government entries are typical fingerprints, not proof.")
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 9pt")
        v.addWidget(note)
        self.resize(440, 640)
        self.clear("Listening ...")

    @staticmethod
    def _esc(s):
        return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def clear(self, msg="Listening ..."):
        self.lbl_best.setText(f"<span style='color:gray'>{self._esc(msg)}</span>")
        self.lbl_info.setText("")
        for name, bar in self.bars:
            name.setText("")
            bar.setValue(0)
            bar.setVisible(False)

    def show_result(self, res):
        rk = res.get("ranking") or []
        if not rk:
            self.clear("No result yet ...")
            return
        best = rk[0]
        pct = int(round(best["conf"] * 100))
        self.lbl_best.setText(f"<span style='font-size:13pt'><b>{self._esc(best['name'])}</b></span><br>"
                              f"<span style='color:gray'>{self._esc(res.get('category', ''))} &nbsp;-&nbsp; "
                              f"confidence {pct} %</span>")
        for i, (name, bar) in enumerate(self.bars):
            if i < len(rk):
                name.setText(self._esc(rk[i]["name"]))
                name.setToolTip(self._esc(rk[i].get("why", "")))
                bar.setValue(int(round(rk[i]["conf"] * 100)))
                bar.setVisible(True)
            else:
                name.setText("")
                bar.setVisible(False)
        rows = []
        for lab, val in res.get("lines", []):
            rows.append(f"<tr><td style='color:gray;padding-right:8px' valign='top'>{self._esc(lab)}</td>"
                        f"<td>{self._esc(val)}</td></tr>")
        self.lbl_info.setText("<table>" + "".join(rows) + "</table>")

    def closeEvent(self, ev):
        self.closed.emit()
        super().closeEvent(ev)


class MainWindow(QtWidgets.QMainWindow):
    SRC_AIRSPY, SRC_SOAPY, SRC_AUDIO, SRC_AUDIO_IQ, SRC_WAV = range(5)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("sdrspec - SDR spectrogram & time-signal decoder")
        self.resize(1500, 950)
        self.engine = Engine()
        self.qs = QtCore.QSettings("sdrspec", "sdrspec")
        self._build_ui()
        self._load_settings()
        self.chk_audio.setChecked(True)          # "Play audio" is on by default (also tells the engine)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(40)
        self.stat_timer = QtCore.QTimer(self)
        self.stat_timer.timeout.connect(self._update_status)
        self.stat_timer.start(500)
        self.hop_timer = QtCore.QTimer(self)
        self.hop_timer.timeout.connect(self._hop_tick)
        self.hop_timer.start(200)
        self._on_source_kind()
        self._update_tuning_marks()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.setCentralWidget(split)
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        lv.setContentsMargins(3, 3, 3, 3)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(278)             # left control panel: 75% of the old 370 px
        split.addWidget(scroll)

        # --- source
        g = QtWidgets.QGroupBox("Source")
        f = QtWidgets.QFormLayout(g)
        self.cmb_source = QtWidgets.QComboBox()
        self.cmb_source.addItems(["Airspy HF+ (direct, airspyhf.dll)", "SoapySDR device",
                                  "Audio input (SDR# via virtual cable)", "Audio input - stereo I/Q",
                                  "WAV file (audio or I/Q)"])
        self.cmb_source.currentIndexChanged.connect(self._on_source_kind)
        f.addRow(self.cmb_source)
        self.src_stack = QtWidgets.QStackedWidget()
        f.addRow(self.src_stack)
        # airspy page
        w = QtWidgets.QWidget()
        ff = QtWidgets.QFormLayout(w)
        ff.setContentsMargins(0, 0, 0, 0)
        self.ed_dll = QtWidgets.QLineEdit()
        self.ed_dll.setPlaceholderText("auto-detect (SDR# folder)")
        ff.addRow("DLL", self._with_browse(self.ed_dll, "airspyhf.dll (airspyhf.dll)"))
        self.cmb_rate = QtWidgets.QComboBox()
        self.cmb_rate.addItems([str(r) for r in sources.AirspyHFSource.DEFAULT_RATES])
        self.cmb_rate.setCurrentText("768000")
        self.cmb_rate.setEditable(True)
        ff.addRow("Sample rate", self.cmb_rate)
        self.chk_hfagc = QtWidgets.QCheckBox("HF AGC")
        self.chk_hfagc.setChecked(True)
        self.chk_agchi = QtWidgets.QCheckBox("AGC threshold high")
        self.chk_lna = QtWidgets.QCheckBox("LNA (+6 dB)")
        self.sp_att = _spin(0, 48, 0, 0, 6, " dB")
        ff.addRow(self.chk_hfagc)
        ff.addRow(self.chk_agchi)
        ff.addRow(self.chk_lna)
        ff.addRow("Att (AGC off)", self.sp_att)
        for wdg in (self.chk_hfagc, self.chk_agchi, self.chk_lna):
            wdg.toggled.connect(self._apply_gain)
        self.sp_att.valueChanged.connect(self._apply_gain)
        self.src_stack.addWidget(w)
        # soapy page
        w = QtWidgets.QWidget()
        ff = QtWidgets.QFormLayout(w)
        ff.setContentsMargins(0, 0, 0, 0)
        self.ed_soapy = QtWidgets.QLineEdit("driver=airspyhf")
        ff.addRow("Device args", self.ed_soapy)
        self.sp_soapy_rate = _spin(1000, 100e6, 768000, 0, 1000, " S/s")
        ff.addRow("Sample rate", self.sp_soapy_rate)
        self.sp_soapy_gain = _spin(-1, 100, -1, 1, 1, " dB")
        self.sp_soapy_gain.setSpecialValueText("auto")
        ff.addRow("Gain", self.sp_soapy_gain)
        self.sp_soapy_bw = _spin(0, 100e6, 0, 0, 1000, " Hz")
        self.sp_soapy_bw.setSpecialValueText("default")
        ff.addRow("HW bandwidth", self.sp_soapy_bw)
        self.src_stack.addWidget(w)
        # audio page
        w = QtWidgets.QWidget()
        ff = QtWidgets.QFormLayout(w)
        ff.setContentsMargins(0, 0, 0, 0)
        self.cmb_audio_in = QtWidgets.QComboBox()
        btn = QtWidgets.QPushButton("Refresh")
        btn.clicked.connect(self._refresh_audio_devices)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.cmb_audio_in, 1)
        row.addWidget(btn)
        ff.addRow("Device", row)
        self.cmb_audio_rate = QtWidgets.QComboBox()
        self.cmb_audio_rate.addItems(["48000", "44100", "96000", "192000", "12000"])
        self.cmb_audio_rate.setEditable(True)
        ff.addRow("Sample rate", self.cmb_audio_rate)
        self.chk_swap = QtWidgets.QCheckBox("Swap I/Q")
        ff.addRow(self.chk_swap)
        hint = QtWidgets.QLabel("SDR#: set Audio output to 'CABLE Input (VB-Audio)', then pick "
                                "'CABLE Output' here. Set mode/BW/frequency in SDR#; enter the "
                                "dial frequency below for WSPR reports. Turn SDR# AGC off/slow "
                                "for WWV/WWVB.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        ff.addRow(hint)
        self.src_stack.addWidget(w)
        # wav page
        w = QtWidgets.QWidget()
        ff = QtWidgets.QFormLayout(w)
        ff.setContentsMargins(0, 0, 0, 0)
        self.ed_wav = QtWidgets.QLineEdit()
        ff.addRow("File", self._with_browse(self.ed_wav, "WAV files (*.wav)"))
        self.chk_realtime = QtWidgets.QCheckBox("Real-time playback")
        self.chk_realtime.setChecked(True)
        self.chk_loop = QtWidgets.QCheckBox("Loop")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.chk_realtime)
        row.addWidget(self.chk_loop)
        ff.addRow(row)
        self.src_stack.addWidget(w)
        self.btn_start = QtWidgets.QPushButton("Start")
        self.btn_start.setCheckable(True)
        self.btn_start.setStyleSheet("QPushButton { background: #c62828; color: white; font-weight: bold;"
                                     " border: 1px solid #8e0000; border-radius: 3px; padding: 2px 8px }"
                                     "QPushButton:hover { background: #d84315 }"
                                     "QPushButton:checked { background: #2e7d32; border-color: #1b5e20 }"
                                     "QPushButton:checked:hover { background: #388e3c }")
        self.btn_start.setFixedSize(72, 24)
        self.btn_start.toggled.connect(self._on_start)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.btn_start)
        row.addStretch(1)               # keep the button at the left edge instead of spanning the box
        f.addRow(row)
        lv.addWidget(g)

        # --- tuning
        g = QtWidgets.QGroupBox("Tuning / demodulation")
        f = QtWidgets.QFormLayout(g)
        self.cmb_preset = QtWidgets.QComboBox()
        self.cmb_preset.addItem("- presets -")
        self.cmb_preset.setMaxVisibleItems(30)
        group = None
        for i, (grp, name, _) in enumerate(PRESETS):
            if grp != group:
                if group is not None:
                    self.cmb_preset.insertSeparator(self.cmb_preset.count())
                group = grp
            self.cmb_preset.addItem(name, i)
        self.cmb_preset.activated.connect(self._apply_preset)
        # the drop-down list is as wide as its longest entry, even though the combo itself is narrow
        _fm = self.cmb_preset.fontMetrics()
        _w = max(_fm.horizontalAdvance(self.cmb_preset.itemText(k)) for k in range(self.cmb_preset.count()))
        self.cmb_preset.view().setMinimumWidth(_w + 48)     # + scrollbar and padding
        f.addRow("Preset", self.cmb_preset)
        self.sp_center = _spin(0, 2_000_000, 10_000 - 30, 3, 1.0, " kHz")
        self.sp_center.valueChanged.connect(self._on_center)
        f.addRow("Center freq", self.sp_center)
        self.sp_tune = _spin(0, 2_000_000, 10_000, 3, 0.1, " kHz")
        self.sp_tune.valueChanged.connect(self._on_tune)
        self.lbl_tune = QtWidgets.QLabel("Tune / dial")
        f.addRow(self.lbl_tune, self.sp_tune)
        self.cmb_mode = QtWidgets.QComboBox()
        self.cmb_mode.addItems(MODES)
        self.cmb_mode.currentTextChanged.connect(self._on_mode)
        f.addRow("Mode", self.cmb_mode)
        self.sp_bw = _spin(50, 300000, 8000, 0, 100, " Hz")
        self.sp_bw.valueChanged.connect(self._on_tune)
        f.addRow("Bandwidth", self.sp_bw)
        self.sp_pitch = _spin(200, 3000, 700, 0, 10, " Hz")
        self.sp_pitch.valueChanged.connect(self._on_tune)
        f.addRow("CW pitch", self.sp_pitch)
        self.chk_agc = QtWidgets.QCheckBox("AGC (speaker only)")
        self.chk_agc.setToolTip("Automatic gain control for the speaker output only; decoders always see raw audio")
        self.chk_agc.setChecked(True)
        self.chk_agc.toggled.connect(self._on_tune)
        f.addRow(self.chk_agc)
        self.chk_audio = QtWidgets.QCheckBox("Play audio")
        self.cmb_audio_out = QtWidgets.QComboBox()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.chk_audio)
        row.addWidget(self.cmb_audio_out, 1)
        f.addRow(row)
        self.sl_vol = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.sl_vol.setRange(0, 100)
        self.sl_vol.setValue(50)
        f.addRow("Volume", self.sl_vol)
        self.chk_audio.toggled.connect(self._on_audio_out)
        self.cmb_audio_out.currentIndexChanged.connect(self._on_audio_out)
        self.sl_vol.valueChanged.connect(self._on_audio_out)
        self.lbl_hint = QtWidgets.QLabel("")
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setStyleSheet("color: #0277bd")
        f.addRow(self.lbl_hint)
        lv.addWidget(g)

        # --- HD Radio (needs nrsc5.exe)
        g = QtWidgets.QGroupBox("HD Radio (FM digital)")
        f = QtWidgets.QFormLayout(g)
        self.chk_hd = QtWidgets.QCheckBox("Auto-decode HD Radio")
        self.chk_hd.setToolTip("In WFM mode, look for the digital HD Radio (NRSC-5) signal on the tuned FM station\n"
                               "and play its digital audio instead of the analog audio whenever it is locked.\n"
                               "Needs nrsc5.exe and the 768000 sample rate. Mono analog is used when no HD signal.")
        self.cmb_hd_prog = QtWidgets.QComboBox()
        for k in range(4):
            self.cmb_hd_prog.addItem(f"HD{k + 1}" + (" (main)" if k == 0 else ""), k)
        self.ed_nrsc5 = QtWidgets.QLineEdit()
        self.ed_nrsc5.setPlaceholderText(find_nrsc5() or "nrsc5.exe (not found)")
        self.lbl_hd = QtWidgets.QLabel("")
        self.lbl_hd.setWordWrap(True)
        self.lbl_hd.setStyleSheet("color: #0277bd")
        self.chk_hd.toggled.connect(self._on_hd)
        self.cmb_hd_prog.currentIndexChanged.connect(self._on_hd)
        self.ed_nrsc5.editingFinished.connect(self._on_hd)
        f.addRow(self.chk_hd)
        f.addRow("Program", self.cmb_hd_prog)
        f.addRow("nrsc5.exe", self._with_browse(self.ed_nrsc5, "nrsc5 (nrsc5.exe)"))
        f.addRow(self.lbl_hd)
        lv.addWidget(g)

        # --- Signal ID (modulation guess)
        g = QtWidgets.QGroupBox("Signal ID (beta)")
        f = QtWidgets.QFormLayout(g)
        self.chk_sigid = QtWidgets.QCheckBox("Identify signal type")
        self.chk_sigid.setToolTip("Measures the strongest signal near the tuned frequency and ranks the most likely\n"
                                  "modulations (CW, FT8, RTTY, SSB, AM, fax, ALE, military data modems ...) in a\n"
                                  "small window, with frequency, bandwidth, speed and typical users.\n"
                                  "Needs an I/Q source. Takes about 10 s to get a first guess, 1-2 min for the\n"
                                  "timing based ones (FT8, WSPR). Nothing is decoded.")
        self.cmb_sigid_win = QtWidgets.QComboBox()
        for khz in (2, 5, 10, 20):
            self.cmb_sigid_win.addItem(f"± {khz} kHz", khz * 1000.0)
        self.cmb_sigid_win.setCurrentIndex(2)
        self.cmb_sigid_win.setToolTip("Search window around the tuned frequency: the strongest signal inside it is\n"
                                      "analysed, so the tuning does not have to be exact.")
        self.chk_sigid.toggled.connect(self._on_sigid)
        self.cmb_sigid_win.currentIndexChanged.connect(self._on_sigid)
        f.addRow(self.chk_sigid)
        f.addRow("Search window", self.cmb_sigid_win)
        self.sigid_win = None
        self.sp_tune.valueChanged.connect(self._sigid_retuned)
        lv.addWidget(g)

        # --- display
        g = QtWidgets.QGroupBox("Display")
        f = QtWidgets.QFormLayout(g)
        sizes = [str(1 << k) for k in range(10, 18)]
        self.cmb_rf_fft = QtWidgets.QComboBox()
        self.cmb_rf_fft.addItems(sizes)
        self.cmb_rf_fft.setCurrentText("8192")
        self.cmb_af_fft = QtWidgets.QComboBox()
        self.cmb_af_fft.addItems(sizes)
        self.cmb_af_fft.setCurrentText("8192")
        self.cmb_rows = QtWidgets.QComboBox()
        for r in (25, 15, 10, 5, 2, 1):
            self.cmb_rows.addItem(f"{r} lines/s", float(r))
        for s, name in ((2, "2 s"), (5, "5 s"), (10, "10 s"), (30, "30 s"), (60, "1 min"),
                        (120, "2 min"), (300, "5 min")):
            self.cmb_rows.addItem(f"1 line / {name}", 1.0 / s)
        self.cmb_rows.setCurrentIndex(1)
        self.cmb_rows.setToolTip("Slow speeds average all FFTs over each line, so a long waterfall still\n"
                                 "shows weak signals (one line per minute = 1440 lines per day).")
        self.sp_hist = _spin(100, 20000, 400, 0, 100, " lines")
        self.sp_hist.setToolTip("Lines kept on screen. Memory: lines x 2048 x 4 bytes per waterfall\n"
                                "(1440 lines = 12 MB, 20000 = 160 MB).")
        self.lbl_span = QtWidgets.QLabel()
        b24 = QtWidgets.QPushButton("24 h")
        b24.setToolTip("1 line per minute, 1440 lines: the waterfalls and level plot cover 24 hours")
        b24.clicked.connect(self._set_24h)
        for wdg in (self.cmb_rf_fft, self.cmb_af_fft):
            wdg.currentTextChanged.connect(self._on_fft)
        self.cmb_rows.currentIndexChanged.connect(self._on_fft)
        self.sp_hist.valueChanged.connect(self._on_fft)
        f.addRow("RF FFT size", self.cmb_rf_fft)
        f.addRow("Audio FFT size", self.cmb_af_fft)
        f.addRow("Waterfall speed", self.cmb_rows)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sp_hist, 1)
        row.addWidget(b24)
        f.addRow("History", row)
        f.addRow(self.lbl_span)
        self.chk_autolvl = QtWidgets.QCheckBox("Auto levels")
        self.chk_autolvl.setChecked(True)
        self.sp_range = _spin(10, 150, 60, 0, 5, " dB range")
        self.sp_floor = _spin(-200, 50, -120, 0, 5, " dB floor")
        f.addRow(self.chk_autolvl)
        f.addRow(self.sp_range)
        f.addRow("Manual floor", self.sp_floor)
        for wdg in (self.chk_autolvl,):
            wdg.toggled.connect(self._on_levels)
        self.sp_range.valueChanged.connect(self._on_levels)
        self.sp_floor.valueChanged.connect(self._on_levels)
        self.cmb_cmap = QtWidgets.QComboBox()
        self.cmb_cmap.addItems(CMAPS)
        self.cmb_cmap.currentTextChanged.connect(self._on_cmap)
        f.addRow("Colours", self.cmb_cmap)
        row = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Save RF PNG")
        b1.clicked.connect(lambda: self._save_png(self.rf_view, "rf"))
        b2 = QtWidgets.QPushButton("Save AF PNG")
        b2.setToolTip("Save the audio waterfall as a PNG")
        b2.clicked.connect(lambda: self._save_png(self.af_view, "audio"))
        row.addWidget(b1)
        row.addWidget(b2)
        f.addRow(row)
        row = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Clear all plots")
        b.setToolTip("Erase the RF and audio waterfalls, the signal-level plot and the wide scan.\n"
                     "Reception carries on; decoder text and spots are kept.")
        b.clicked.connect(self._clear_plots)
        row.addWidget(b)
        b = QtWidgets.QPushButton("Wide scan...")
        b.setToolTip("Step the receiver across a frequency range and stitch the captures\n"
                     "into one spectrum wider than the sample rate (e.g. 0 - 30 MHz).")
        b.clicked.connect(self._open_scan)
        row.addWidget(b)
        f.addRow(row)
        self.scan_win = None
        lv.addWidget(g)

        # --- long recordings
        g = QtWidgets.QGroupBox("Logging (long recordings)")
        f = QtWidgets.QFormLayout(g)
        self.chk_log = QtWidgets.QCheckBox("Log level + save waterfalls")
        self.chk_log.setToolTip("Writes level.csv continuously (one line per waterfall line) and saves the RF,\n"
                                "audio and level plots as PNGs every N minutes and on Stop.\n"
                                "Keeps the PC from going to sleep while running.")
        self.chk_log.toggled.connect(self._on_log)
        f.addRow(self.chk_log)
        self.ed_logdir = QtWidgets.QLineEdit(os.path.join(os.path.expanduser("~"), "sdrspec_logs"))
        f.addRow("Folder", self._with_browse_dir(self.ed_logdir))
        self.sp_autosave = _spin(1, 1440, 60, 0, 5, " min")
        f.addRow("Save PNGs every", self.sp_autosave)
        self.lbl_log = QtWidgets.QLabel("")
        self.lbl_log.setWordWrap(True)
        self.lbl_log.setStyleSheet("color: gray")
        f.addRow(self.lbl_log)
        self.log_dir = None
        self.autosave_timer = QtCore.QTimer(self)
        self.autosave_timer.timeout.connect(self._autosave)
        lv.addWidget(g)

        # --- decoders
        g = QtWidgets.QGroupBox("Decoders")
        f = QtWidgets.QFormLayout(g)
        self.chk_dec = {}
        grid = QtWidgets.QGridLayout()
        for i, (name, label) in enumerate((
                ("WWVB", "WWVB"), ("WWV", "WWV/WWVH"), ("DCF77", "DCF77"), ("MSF", "MSF"),
                ("JJY", "JJY"), ("WSPR", "WSPR"), ("FT8", "FT8"), ("FT4", "FT4"),
                ("CW", "CW (Morse)"), ("RTTY", "RTTY"), ("NAVTEX", "NAVTEX"), ("FAX", "Weather fax"))):
            c = QtWidgets.QCheckBox(label)
            c.toggled.connect(self._on_decoders)
            self.chk_dec[name] = c
            grid.addWidget(c, i // 2, i % 2)
        f.addRow(grid)
        self.sp_tone = _spin(0, 5000, 0, 1, 1, " Hz")
        self.sp_tone.setSpecialValueText("auto")
        self.sp_tone.valueChanged.connect(self._on_decoders)
        f.addRow("LF time tone", self.sp_tone)
        self.cmb_baud = QtWidgets.QComboBox()
        self.cmb_baud.addItems(["45.45", "50", "75", "100"])
        self.cmb_baud.setEditable(True)
        self.cmb_shift = QtWidgets.QComboBox()
        self.cmb_shift.addItems(["170", "200", "425", "450", "850"])
        self.cmb_shift.setEditable(True)
        self.cmb_pol = QtWidgets.QComboBox()
        self.cmb_pol.addItems(["auto", "normal", "reverse"])
        for w_ in (self.cmb_baud, self.cmb_shift, self.cmb_pol):
            w_.currentTextChanged.connect(self._on_decoders)
        f.addRow("RTTY baud", self.cmb_baud)
        f.addRow("RTTY shift", self.cmb_shift)
        f.addRow("RTTY polarity", self.cmb_pol)
        self.cmb_lpm = QtWidgets.QComboBox()
        self.cmb_lpm.addItems(["120", "60", "90", "240"])
        self.cmb_ioc = QtWidgets.QComboBox()
        self.cmb_ioc.addItems(["576", "288"])
        self.sp_ppm = _spin(-2000, 2000, 0, 0, 10, " ppm")
        self.cmb_lpm.currentTextChanged.connect(self._on_decoders)
        self.cmb_ioc.currentTextChanged.connect(self._on_decoders)
        self.sp_ppm.valueChanged.connect(self._on_decoders)
        f.addRow("Fax LPM", self.cmb_lpm)
        f.addRow("Fax IOC", self.cmb_ioc)
        f.addRow("Fax slant", self.sp_ppm)
        self.sp_cwtone = _spin(0, 3000, 0, 0, 10, " Hz")
        self.sp_cwtone.setSpecialValueText("auto")
        self.sp_cwtone.valueChanged.connect(self._on_decoders)
        f.addRow("CW tone", self.sp_cwtone)
        self.cmb_wspr = QtWidgets.QComboBox()
        self.cmb_wspr.addItem("Built-in", "native")
        self.cmb_wspr.addItem("WSJT-X wsprd.exe", "wsprd")
        self.cmb_wspr.currentIndexChanged.connect(self._on_decoders)
        f.addRow("WSPR decoder", self.cmb_wspr)
        self.ed_wsprd = QtWidgets.QLineEdit()
        self.ed_wsprd.setPlaceholderText(find_wsprd() or "optional: wsprd.exe from WSJT-X")
        self.ed_wsprd.editingFinished.connect(self._on_decoders)
        f.addRow("wsprd", self._with_browse(self.ed_wsprd, "wsprd (wsprd.exe)"))
        self.chk_deep = QtWidgets.QCheckBox("WSPR deep search")
        self.chk_deep.toggled.connect(self._on_decoders)
        f.addRow(self.chk_deep)
        self.chk_wsprnet = QtWidgets.QCheckBox("Upload WSPR to wsprnet.org")
        self.chk_wsprnet.setToolTip("Report every decoded WSPR spot to wsprnet.org under your callsign and\n"
                                    "locator, like WSJT-X does. Live reception only (not WAV playback).\n"
                                    "The dial frequency and PC clock must be right.")
        self.chk_wsprnet.toggled.connect(self._on_wsprnet)
        f.addRow(self.chk_wsprnet)
        self.ed_call = QtWidgets.QLineEdit()
        self.ed_call.setPlaceholderText("your callsign")
        self.ed_grid = QtWidgets.QLineEdit()
        self.ed_grid.setPlaceholderText("locator, e.g. FN42ab")
        self.ed_grid.setMaxLength(6)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ed_call)
        row.addWidget(self.ed_grid)
        f.addRow("Call / grid", row)
        self.uploader = wsprnet.Uploader(lambda kind, text: self.engine.events.put(("WSPRnet", kind, text)))
        self._upload_skip_noted = False
        self.chk_hop = QtWidgets.QCheckBox("WSPR band hop every")
        self.chk_hop.setToolTip("Listen to each ticked band for N complete 2-minute WSPR cycles, then move to\n"
                                "the next band (changing a few seconds before the even minute). Every spot is\n"
                                "logged and uploaded with the dial frequency that was in use when it was received.\n"
                                "Needs the Airspy HF+ or SoapySDR source.")
        self.sp_hop = QtWidgets.QSpinBox()
        self.sp_hop.setRange(1, 720)
        self.sp_hop.setValue(2)
        self.sp_hop.setSuffix(" cycle(s)")
        self.btn_bands = QtWidgets.QToolButton()
        self.btn_bands.setText("Bands")
        self.btn_bands.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QtWidgets.QMenu(self.btn_bands)
        self.act_band = {}
        for band, _f in WSPR_BANDS:
            a = menu.addAction(band)
            a.setCheckable(True)
            a.setChecked(band not in ("2200m", "630m", "60m"))
            a.toggled.connect(self._on_hop_cfg)
            self.act_band[band] = a
        self.btn_bands.setMenu(menu)
        self.chk_hop.toggled.connect(self._on_hop_cfg)
        self.sp_hop.valueChanged.connect(self._on_hop_cfg)
        f.addRow(self.chk_hop)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sp_hop, 1)
        row.addWidget(self.btn_bands)
        f.addRow(row)
        self.lbl_hop = QtWidgets.QLabel("")
        self.lbl_hop.setStyleSheet("color: #0277bd")
        f.addRow(self.lbl_hop)
        b = QtWidgets.QPushButton("Time-station survey...")
        b.setToolTip("Visit WWVB and every WWV frequency in turn for N seconds each, decoding and playing\n"
                     "audio as usual, and plot the RF and audio strength of all of them on one graph.")
        b.clicked.connect(self._open_survey)
        f.addRow(b)
        self.survey_win = None
        self.hop = None             # frequency hopping in progress (WSPR bands or time stations)
        self.chk_rec = QtWidgets.QCheckBox("Record decoder audio (WAV)")
        self.chk_rec.setToolTip("Records the 12 kHz audio the decoders see")
        self.chk_rec.toggled.connect(self._on_record)
        f.addRow(self.chk_rec)
        lv.addWidget(g)
        lv.addStretch(1)
        # dropdowns size themselves to their longest entry, which would force the narrow left panel wide
        for cb in left.findChildren(QtWidgets.QComboBox):
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
        for fl in left.findChildren(QtWidgets.QFormLayout):     # label above field when a row is too wide
            fl.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)

        # --- right side
        right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([278, 1222])
        self.rf_view = WaterfallView("RF spectrum (click to tune)", "kHz")
        self.rf_view.clicked.connect(self._on_click_tune)
        self.af_view = WaterfallView("Audio spectrum", "Hz")
        right.addWidget(self.rf_view)
        right.addWidget(self.af_view)
        self.level_view = LevelView()
        right.addWidget(self.level_view)
        dec = QtWidgets.QWidget()
        dv = QtWidgets.QVBoxLayout(dec)
        dv.setContentsMargins(0, 0, 0, 0)
        mono = QtGui.QFont("Consolas", 10)
        self.tapes, self.tape_lbl, self.last_lbl, self.tape_rows = {}, {}, {}, {}
        grid = QtWidgets.QGridLayout()
        for i, name in enumerate(("WWVB", "WWV", "DCF77", "MSF", "JJY")):
            self.tapes[name] = ["·"] * 60
            lab = QtWidgets.QLabel(f"<b>{name}</b>")
            grid.addWidget(lab, i, 0)
            t = QtWidgets.QLabel()
            t.setFont(mono)
            t.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(t, i, 1)
            last = QtWidgets.QLabel("-")
            last.setFont(mono)
            grid.addWidget(last, i, 2)
            self.tape_lbl[name], self.last_lbl[name] = t, last
            self.tape_rows[name] = (lab, t, last)
            self._render_tape(name)
        grid.setColumnStretch(2, 1)
        dv.addLayout(grid)
        tabs = QtWidgets.QTabWidget()
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(mono)
        self.log.setMaximumBlockCount(3000)
        tabs.addTab(self.log, "Decoder log")
        self.tbl_spots = QtWidgets.QTableWidget(0, 8)
        self.tbl_spots.setHorizontalHeaderLabels(["Date", "UTC", "Mode", "SNR", "DT", "Freq (MHz)", "Drift", "Message"])
        self.tbl_spots.horizontalHeader().setStretchLastSection(True)
        tabs.addTab(self.tbl_spots, "Spots (WSPR/FT8/FT4)")
        self.text_views, self.text_info = {}, {}
        for name in ("CW", "RTTY", "NAVTEX"):
            page = QtWidgets.QWidget()
            cv = QtWidgets.QVBoxLayout(page)
            cv.setContentsMargins(2, 2, 2, 2)
            row = QtWidgets.QHBoxLayout()
            info = QtWidgets.QLabel(f"{name} decoder off")
            info.setFont(mono)
            row.addWidget(info, 1)
            b = QtWidgets.QPushButton("Clear")
            row.addWidget(b)
            cv.addLayout(row)
            view = QtWidgets.QPlainTextEdit()
            view.setReadOnly(True)
            view.setFont(QtGui.QFont("Consolas", 12))
            view.setMaximumBlockCount(5000)
            b.clicked.connect(view.clear)
            cv.addWidget(view)
            tabs.addTab(page, name)
            self.text_views[name], self.text_info[name] = view, info
        self.cw_text, self.lbl_cw = self.text_views["CW"], self.text_info["CW"]
        faxp = QtWidgets.QWidget()
        fv = QtWidgets.QVBoxLayout(faxp)
        fv.setContentsMargins(2, 2, 2, 2)
        row = QtWidgets.QHBoxLayout()
        self.lbl_fax = QtWidgets.QLabel("fax decoder off")
        row.addWidget(self.lbl_fax, 1)
        for text, fn in (("New chart", self._fax_clear), ("Save PNG", self._fax_save)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        fv.addLayout(row)
        self.fax_glw = pg.GraphicsLayoutWidget()
        self.fax_vb = self.fax_glw.addViewBox(invertY=True, lockAspect=True)
        self.fax_img = pg.ImageItem()
        self.fax_vb.addItem(self.fax_img)
        fv.addWidget(self.fax_glw)
        tabs.addTab(faxp, "Fax")
        self.fax_lines, self.fax_dirty = [], False
        self.tab_index = {"CW": 2, "RTTY": 3, "NAVTEX": 4, "FAX": 5, "WSPR": 1, "FT8": 1, "FT4": 1}
        self.tabs = tabs
        dv.addWidget(tabs)
        right.addWidget(dec)
        right.setSizes([340, 250, 170, 240])
        self.status = QtWidgets.QLabel()
        self.statusBar().addWidget(self.status, 1)
        self._refresh_audio_devices()

    def _with_browse(self, edit, filt):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        b = QtWidgets.QPushButton("...")
        b.setFixedWidth(28)

        def pick():
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select file", edit.text(), filt)
            if p:
                edit.setText(p)
                edit.editingFinished.emit()
        b.clicked.connect(pick)
        h.addWidget(b)
        return w

    def _with_browse_dir(self, edit):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(edit, 1)
        b = QtWidgets.QPushButton("...")
        b.setFixedWidth(28)

        def pick():
            p = QtWidgets.QFileDialog.getExistingDirectory(self, "Log folder", edit.text())
            if p:
                edit.setText(p)
        b.clicked.connect(pick)
        h.addWidget(b)
        return w

    def _refresh_audio_devices(self):
        for cmb, kind in ((self.cmb_audio_in, "input"), (self.cmb_audio_out, "output")):
            cur = cmb.currentText()
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItem("(system default)", None)
            for idx, name in sources.list_audio_devices(kind):
                cmb.addItem(name, idx)
            i = cmb.findText(cur)
            if i < 0 and kind == "input":
                i = next((k for k in range(cmb.count()) if "CABLE Output" in cmb.itemText(k)), 0)
            cmb.setCurrentIndex(max(0, i))
            cmb.blockSignals(False)

    # ------------------------------------------------------------------ settings
    def _load_settings(self):
        q = self.qs
        get = lambda k, d: q.value(k, d)  # noqa: E731
        self.cmb_source.setCurrentIndex(int(get("source", 0)))
        self.ed_dll.setText(get("dll", ""))
        self.cmb_rate.setCurrentText(str(get("rate", "768000")))
        self.ed_wav.setText(get("wav", ""))
        self.ed_wsprd.setText(get("wsprd", ""))
        self.cmb_wspr.setCurrentIndex(max(0, self.cmb_wspr.findData(get("wspr_backend", "native"))))
        self.ed_soapy.setText(get("soapy", "driver=airspyhf"))
        i = self.cmb_audio_in.findText(get("audio_in", ""))
        if i >= 0:
            self.cmb_audio_in.setCurrentIndex(i)
        self.sp_center.setValue(float(get("center_khz", 9970.0)))
        self.sp_tune.setValue(float(get("tune_khz", 10000.0)))
        self.cmb_mode.setCurrentText(get("mode", "AM"))
        self.sp_bw.setValue(float(get("bw", 8000)))
        self.cmb_cmap.setCurrentText(get("cmap", "turbo"))
        i = self.cmb_rows.findText(get("speed", "15 lines/s"))
        self.cmb_rows.setCurrentIndex(i if i >= 0 else 1)
        self.sp_hist.setValue(float(get("history", 400)))
        self.ed_logdir.setText(get("logdir", self.ed_logdir.text()))
        self.sp_autosave.setValue(float(get("autosave_min", 60)))
        self.level_view.sp_cal.setValue(float(get("level_cal", 0)))
        self.ed_call.setText(get("wsprnet_call", ""))
        self.ed_grid.setText(get("wsprnet_grid", ""))
        if str(get("wsprnet_upload", "false")).lower() == "true" and self._station():
            self.chk_wsprnet.setChecked(True)
        self.sp_hop.setValue(int(get("wspr_hop_cycles", 2)))
        bands = get("wspr_hop_bands", None)
        if bands is not None:
            for band, a in self.act_band.items():
                a.setChecked(band in str(bands).split(","))
        self.ed_nrsc5.setText(get("nrsc5", ""))
        self.cmb_hd_prog.setCurrentIndex(max(0, min(3, int(get("hd_program", 0)))))
        self.chk_hd.setChecked(str(get("hd_on", "false")).lower() == "true")
        self.cmb_sigid_win.setCurrentIndex(max(0, min(3, int(get("sigid_window", 2)))))
        self.chk_sigid.setChecked(str(get("sigid_on", "false")).lower() == "true")
        self._on_fft()

    def _save_settings(self):
        q = self.qs
        q.setValue("source", self.cmb_source.currentIndex())
        q.setValue("dll", self.ed_dll.text())
        q.setValue("rate", self.cmb_rate.currentText())
        q.setValue("wav", self.ed_wav.text())
        q.setValue("wsprd", self.ed_wsprd.text())
        q.setValue("wspr_backend", self.cmb_wspr.currentData())
        q.setValue("soapy", self.ed_soapy.text())
        q.setValue("audio_in", self.cmb_audio_in.currentText())
        q.setValue("center_khz", self.sp_center.value())
        q.setValue("tune_khz", self.sp_tune.value())
        q.setValue("mode", self.cmb_mode.currentText())
        q.setValue("bw", self.sp_bw.value())
        q.setValue("cmap", self.cmb_cmap.currentText())
        q.setValue("speed", self.cmb_rows.currentText())
        q.setValue("history", self.sp_hist.value())
        q.setValue("logdir", self.ed_logdir.text())
        q.setValue("autosave_min", self.sp_autosave.value())
        q.setValue("level_cal", self.level_view.sp_cal.value())
        q.setValue("wsprnet_call", self.ed_call.text().strip().upper())
        q.setValue("wsprnet_grid", self.ed_grid.text().strip())
        q.setValue("wsprnet_upload", "true" if self.chk_wsprnet.isChecked() else "false")
        if self.scan_win is not None:
            q.setValue("scan_lo_khz", self.scan_win.sp_lo.value())
            q.setValue("scan_hi_khz", self.scan_win.sp_hi.value())
            q.setValue("scan_wf_lines", self.scan_win.sp_lines.value())
            q.setValue("scan_wf_line", self.scan_win.cmb_line.currentText())
        q.setValue("nrsc5", self.ed_nrsc5.text())
        q.setValue("hd_program", self.cmb_hd_prog.currentIndex())
        q.setValue("hd_on", "true" if self.chk_hd.isChecked() else "false")
        q.setValue("sigid_on", "true" if self.chk_sigid.isChecked() else "false")
        q.setValue("sigid_window", self.cmb_sigid_win.currentIndex())
        if self.sigid_win is not None and self.sigid_win.isVisible():
            q.setValue("sigid_geometry", self.sigid_win.saveGeometry())
        q.setValue("wspr_hop_cycles", self.sp_hop.value())
        q.setValue("wspr_hop_bands", ",".join(b for b, a in self.act_band.items() if a.isChecked()))
        if self.survey_win is not None:
            q.setValue("survey_dwell_s", self.survey_win.sp_dwell.value())

    # ------------------------------------------------------------------ hopping: WSPR bands, time stations
    def _on_hop_cfg(self, *_):
        """WSPR band-hop checkbox, cycle count or band list changed."""
        if self.hop and self.hop["kind"] == "wspr":
            self._hop_stop()
        if not self.chk_hop.isChecked():
            return
        items = [WSPR_HOP[b] for b, a in self.act_band.items() if a.isChecked()]
        if not items:
            self.lbl_hop.setText("band hop: tick at least one band")
            return
        self._hop_start("wspr", items, self.sp_hop.value())

    def _open_survey(self):
        if self.survey_win is None:
            self.survey_win = SurveyWindow(self._logline, self)
            self.survey_win.sp_dwell.setValue(float(self.qs.value("survey_dwell_s", 60)))
            self.survey_win.toggled.connect(self._on_survey)
        self.survey_win.show()
        self.survey_win.raise_()
        self.survey_win.activateWindow()

    def _on_survey(self, on):
        if not on:
            if self.hop and self.hop["kind"] == "time":
                self._hop_stop()
            return
        items = self.survey_win.selected()
        if not items:
            self.survey_win.set_running(False)
            QtWidgets.QMessageBox.information(self.survey_win, "Time-station survey", "Tick at least one station.")
            return
        self._hop_start("time", items, self.survey_win.sp_dwell.value())

    def _hop_start(self, kind, items, n):
        self._hop_stop()
        self.hop = dict(kind=kind, items=items, n=n, i=0, applied=False, next=0.0, t_set=0.0, acc=None)
        self._hop_tick()

    def _hop_stop(self, why=None):
        h = self.hop
        if not h:
            return
        if h["kind"] == "time":
            self._survey_point()
        self.hop = None
        self.lbl_hop.setText("")
        if h["kind"] == "wspr":
            self.chk_hop.blockSignals(True)
            self.chk_hop.setChecked(False)
            self.chk_hop.blockSignals(False)
        elif self.survey_win is not None:
            self.survey_win.set_running(False)
            self.survey_win.lbl.setText(f"survey stopped{': ' + why if why else ''}")
        self._logline(f"{'WSPR band hop' if h['kind'] == 'wspr' else 'time-station survey'} stopped"
                      + (f": {why}" if why else ""), "#c62828" if why else "gray")

    def _hop_tick(self):
        h = self.hop
        if not h:
            return
        src = self.engine.source
        wspr = h["kind"] == "wspr"
        if not self.engine.running or src is None:
            h["applied"] = False
            msg = "waiting for Start"
            self.lbl_hop.setText(f"band hop: {msg}" if wspr else "")
            if not wspr:
                self.survey_win.lbl.setText(f"survey: {msg}")
            return
        if not src.hardware_tuning:
            self._hop_stop("it needs a tunable receiver (Airspy HF+ or SoapySDR source)")
            return
        now = time.time()
        if h["applied"]:
            left = h["next"] - now
            if left > 0:
                name = h["items"][h["i"]][0]
                nxt = h["items"][(h["i"] + 1) % len(h["items"])][0]
                if wspr:
                    self.lbl_hop.setText(f"band hop: {name}, then {nxt} in {int(left) // 60}:{int(left) % 60:02d}")
                else:
                    self.survey_win.lbl.setText(f"listening to {name}, {left:.0f} s left; next {nxt}")
                    if now > h["t_set"] + 0.7:      # skip the retune; then sample the level meters
                        h["acc"]["rf"].append(self.engine.stats["rf_db"])
                        h["acc"]["af"].append(self.engine.stats["level_db"])
                        nz = self.engine.stats["noise_dbhz"]
                        if nz is not None:          # keep the latest: it is averaged over the whole visit
                            lo, hi = self._passband()
                            h["acc"]["noise"] = [nz + 10 * math.log10(max(hi - lo, 1.0))]
                return
            if not wspr:
                self._survey_point()
            h["i"] = (h["i"] + 1) % len(h["items"])
        name, p = h["items"][h["i"]]
        self._apply_settings(name, p, note="hop")
        h["applied"], h["t_set"] = True, now
        h["acc"] = dict(rf=[], noise=[], af=[])
        if wspr:
            # N complete cycles, then change 2.5 s before the even minute: the last transmission
            # ended ~7 s earlier and the next starts 1 s after the minute
            h["next"] = (math.ceil((now + 1.0) / 120.0) + h["n"]) * 120.0 - 2.5
        else:
            h["next"] = now + h["n"]
            self.survey_win.lbl.setText(f"listening to {name}, {h['n']:.0f} s left")

    def _survey_point(self):
        """End of a visit: plot the median RF and audio level measured during it."""
        h = self.hop
        acc = h and h["acc"]
        if not acc or not acc["rf"] or self.survey_win is None:
            return
        cal = self.level_view.sp_cal.value()
        noise = float(np.median(acc["noise"])) + cal if acc["noise"] else float("nan")
        self.survey_win.add_point(h["items"][h["i"]][0], (h["t_set"] + time.time()) / 2,
                                  float(np.median(acc["rf"])) + cal, noise, float(np.median(acc["af"])))
        h["acc"] = None

    # ------------------------------------------------------------------ plots: clear, wide scan
    def _clear_plots(self):
        self.rf_view.clear()
        self.af_view.clear()
        self.level_view.clear()
        if self.scan_win is not None:
            self.scan_win.clear()
        if self.survey_win is not None:
            self.survey_win.clear()

    def _open_scan(self):
        if self.scan_win is None:
            self.scan_win = ScanWindow(self.engine, self._logline, self)
            self.scan_win.sp_lo.setValue(float(self.qs.value("scan_lo_khz", 0)))
            self.scan_win.sp_hi.setValue(float(self.qs.value("scan_hi_khz", 30000)))
            self.scan_win.sp_lines.setValue(float(self.qs.value("scan_wf_lines", 500)))
            i = self.scan_win.cmb_line.findText(str(self.qs.value("scan_wf_line", "sweep")))
            self.scan_win.cmb_line.setCurrentIndex(max(0, i))
            self.scan_win.set_colormap(self.cmb_cmap.currentText())
            self.scan_win.tune.connect(self._on_scan_tune)
        self.scan_win.show()
        self.scan_win.raise_()
        self.scan_win.activateWindow()

    def _on_scan_tune(self, hz):
        """Click on the wide scan: move the receiver there (centre 30 kHz below, like the presets)."""
        if self._kind() == self.SRC_AUDIO:
            return
        hz = round(hz / 100.0) * 100.0
        self.sp_tune.blockSignals(True)
        self.sp_tune.setValue(hz / 1e3)
        self.sp_tune.blockSignals(False)
        self.sp_center.setValue((hz - 30e3 if hz > 60e3 else hz + 30e3) / 1e3)
        self._on_tune()
        self.rf_view.set_xrange(hz - 15e3, hz + 15e3)

    # ------------------------------------------------------------------ wsprnet upload
    def _station(self):
        """(callsign, grid) for wsprnet reports, or None if they aren't filled in properly."""
        call, grid = self.ed_call.text().strip().upper(), self.ed_grid.text().strip().upper()
        return (call, grid) if wsprnet.valid_call(call) and wsprnet.valid_grid(grid) else None

    def _on_wsprnet(self, on):
        if on and not self._station():
            self.chk_wsprnet.blockSignals(True)
            self.chk_wsprnet.setChecked(False)
            self.chk_wsprnet.blockSignals(False)
            QtWidgets.QMessageBox.information(
                self, "wsprnet.org upload",
                "Enter your callsign and Maidenhead locator (4 or 6 characters, e.g. FN42 or FN42ab) "
                "in the Call / grid boxes first.")
            return
        self._upload_skip_noted = False
        if on:
            self._logline("WSPR spots will be uploaded to wsprnet.org as %s %s" % self._station(), "#2e7d32")

    def _upload_spot(self, spot):
        st = self._station()
        if not self.chk_wsprnet.isChecked() or not st:
            return
        if isinstance(self.engine.source, sources.WavFileSource):
            if not self._upload_skip_noted:
                self._upload_skip_noted = True
                self._logline("WSPRnet: spots from WAV playback are not uploaded", "gray")
            return
        q = wsprnet.spot_query(spot, st[0], st[1], self.engine.dial_hz)
        if q:
            self.uploader.submit(q)

    def closeEvent(self, ev):
        self._save_settings()
        self.engine.stop()
        self._stop_logging()
        super().closeEvent(ev)

    # ------------------------------------------------------------------ handlers
    def _kind(self):
        return self.cmb_source.currentIndex()

    def _is_iq_kind(self):
        return self._kind() in (self.SRC_AIRSPY, self.SRC_SOAPY, self.SRC_AUDIO_IQ, self.SRC_WAV)

    def _on_source_kind(self):
        k = self._kind()
        self.src_stack.setCurrentIndex({self.SRC_AIRSPY: 0, self.SRC_SOAPY: 1, self.SRC_AUDIO: 2,
                                        self.SRC_AUDIO_IQ: 2, self.SRC_WAV: 3}[k])
        self.chk_swap.setVisible(k == self.SRC_AUDIO_IQ)
        audio_only = k == self.SRC_AUDIO
        self.rf_view.setVisible(not audio_only)
        for wdg in (self.sp_center, self.cmb_mode, self.sp_bw, self.sp_pitch, self.chk_agc):
            wdg.setEnabled(not audio_only)
        self.lbl_tune.setText("SDR# dial" if audio_only else "Tune / dial")

    def _make_source(self):
        k = self._kind()
        center = self.sp_center.value() * 1e3
        if k == self.SRC_AIRSPY:
            return sources.AirspyHFSource(center, fs=int(float(self.cmb_rate.currentText())),
                                          dll_path=self.ed_dll.text().strip() or None,
                                          hf_agc=self.chk_hfagc.isChecked(), agc_high=self.chk_agchi.isChecked(),
                                          att_db=int(self.sp_att.value()), lna=self.chk_lna.isChecked())
        if k == self.SRC_SOAPY:
            g = self.sp_soapy_gain.value()
            return sources.SoapySource(self.ed_soapy.text(), center, self.sp_soapy_rate.value(),
                                       gain=None if g < 0 else g, hw_bw=self.sp_soapy_bw.value() or None)
        if k in (self.SRC_AUDIO, self.SRC_AUDIO_IQ):
            return sources.AudioSource(self.cmb_audio_in.currentData(), float(self.cmb_audio_rate.currentText()),
                                       iq=k == self.SRC_AUDIO_IQ, swap_iq=self.chk_swap.isChecked(),
                                       center_hz=center)
        path = self.ed_wav.text().strip()
        if not os.path.isfile(path):
            raise RuntimeError("choose a WAV file first")
        src = sources.WavFileSource(path, realtime=self.chk_realtime.isChecked(), loop=self.chk_loop.isChecked())
        if src.is_complex and src.center_hz:
            self.sp_center.blockSignals(True)
            self.sp_center.setValue(src.center_hz / 1e3)
            self.sp_center.blockSignals(False)
        elif src.is_complex:
            src.center_hz = center
        return src

    def _on_start(self, on):
        if not on:
            self.engine.stop()
            if self.scan_win is not None:
                self.scan_win.finished()
            self._poll()
            self._stop_logging()
            self.btn_start.setText("Start")
            self.cmb_source.setEnabled(True)
            self.src_stack.setEnabled(True)
            return
        try:
            self._push_all()
            src = self._make_source()
            self.engine.start(src)
        except Exception as e:
            self.btn_start.blockSignals(True)
            self.btn_start.setChecked(False)
            self.btn_start.blockSignals(False)
            QtWidgets.QMessageBox.critical(self, "Cannot start", str(e))
            return
        if isinstance(src, sources.AirspyHFSource):
            cur = int(src.fs)
            self.cmb_rate.clear()
            self.cmb_rate.addItems([str(r) for r in src.rates])
            self.cmb_rate.setCurrentText(str(cur))
        self.btn_start.setText("Stop")
        self.cmb_source.setEnabled(False)
        self.src_stack.setEnabled(False)
        self._logline(f"started: {src.describe()}", "#2e7d32")
        if self.chk_rec.isChecked():
            self._on_record(True)
        if self.chk_log.isChecked():
            self._start_logging()
        self._update_tuning_marks()

    def _push_all(self):
        self._on_tune()
        self._on_fft()
        self._on_decoders()
        self._on_audio_out()
        self._on_levels()

    def _on_center(self):
        hz = self.sp_center.value() * 1e3
        src = self.engine.source
        if src is not None and self.engine.running:
            if src.hardware_tuning or src.is_complex:
                self.engine.set_center(hz)
        self._update_tuning_marks()

    def _on_tune(self, *_):
        tune = self.sp_tune.value() * 1e3
        src = self.engine.source
        if src is not None and self.engine.running and src.is_complex and src.hardware_tuning \
                and self.engine.scan is None:
            if abs(tune - src.center_hz) > 0.45 * src.fs:
                self.sp_center.setValue(tune / 1e3)
        self.engine.dial_hz = tune
        self.engine.set_demod(mode=self.cmb_mode.currentText(), bw=self.sp_bw.value(), tune_hz=tune,
                              cw_pitch=self.sp_pitch.value(), agc=self.chk_agc.isChecked())
        self._update_tuning_marks()

    def _on_mode(self, mode):
        defaults = {"AM": 8000, "USB": 2800, "LSB": 2800, "CW": 500, "NFM": 12000, "WFM": 200000}
        self.sp_bw.blockSignals(True)
        self.sp_bw.setValue(defaults.get(mode, 3000))
        self.sp_bw.blockSignals(False)
        self._update_tune_step()
        self._on_tune()
        if self.chk_hd.isChecked():
            self._on_hd()

    def _update_tune_step(self):
        """Arrow keys / mouse wheel on the Tune box step 100 kHz in WFM (FM broadcast channels), else 100 Hz."""
        self.sp_tune.setSingleStep(100.0 if self.cmb_mode.currentText() == "WFM" else 0.1)

    def _on_click_tune(self, hz):
        if self._kind() == self.SRC_AUDIO:
            return
        mode = self.cmb_mode.currentText()
        step = 10.0 if mode == "CW" else 100e3 if mode == "WFM" else 100.0
        self.sp_tune.setValue(round(hz / step) * step / 1e3)

    def _passband(self):
        """Demodulator passband relative to the tune frequency, in Hz."""
        bw = self.sp_bw.value()
        return {"USB": (100, bw), "LSB": (-bw, -100)}.get(self.cmb_mode.currentText(), (-bw / 2, bw / 2))

    def _update_tuning_marks(self):
        tune = self.sp_tune.value() * 1e3
        bw = self.sp_bw.value()
        mode = self.cmb_mode.currentText()
        lo, hi = self._passband()
        self.rf_view.set_tuning(tune, tune + lo, tune + hi)
        if mode == "CW":
            p = self.sp_pitch.value()
            self.af_view.set_tuning(p, p - bw / 2, p + bw / 2)
        else:
            self.af_view.set_tuning(None)

    def _on_fft(self, *_):
        rps = self.cmb_rows.currentData()
        hist = int(self.sp_hist.value())
        for v in (self.rf_view, self.af_view):
            v.set_rows_per_sec(rps)
            v.set_history(hist)
        span = hist / rps
        self.lbl_span.setText(f"= {span / 3600:.1f} h" if span >= 5400 else f"= {span / 60:.1f} min"
                              if span >= 120 else f"= {span:.0f} s")
        if (int(self.cmb_rf_fft.currentText()), int(self.cmb_af_fft.currentText()), rps) != \
                (self.engine.rf_nfft, self.engine.af_nfft, self.engine.rows_per_sec):
            self.engine.set_fft(int(self.cmb_rf_fft.currentText()), int(self.cmb_af_fft.currentText()), rps)

    def _set_24h(self):
        self.cmb_rows.setCurrentIndex(self.cmb_rows.findData(1.0 / 60))
        self.sp_hist.setValue(1440)

    # ------------------------------------------------------------------ logging
    def _on_log(self, on):
        if not on:
            self._stop_logging()
        elif self.engine.running:
            self._start_logging()

    def _start_logging(self):
        if self.log_dir:
            return
        base = self.ed_logdir.text().strip() or os.path.join(os.path.expanduser("~"), "sdrspec_logs")
        d = os.path.join(base, time.strftime("%Y%m%d_%H%M%SZ", time.gmtime()) +
                         f"_{self.sp_tune.value():.1f}kHz")
        try:
            os.makedirs(d, exist_ok=True)
            self.level_view.open_csv(os.path.join(d, "level.csv"))
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Logging", f"Cannot write to {d}:\n{e}")
            self.chk_log.setChecked(False)
            return
        self.log_dir = d
        with open(os.path.join(d, "settings.txt"), "w", encoding="utf-8") as f:
            src = self.engine.source
            f.write(f"started   {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}\n"
                    f"source    {src.describe() if src else '-'}\n"
                    f"tune      {self.sp_tune.value():.3f} kHz   mode {self.cmb_mode.currentText()}   "
                    f"bw {self.sp_bw.value():.0f} Hz\n"
                    f"waterfall {self.cmb_rows.currentText()}, {int(self.sp_hist.value())} lines, "
                    f"RF FFT {self.cmb_rf_fft.currentText()}, audio FFT {self.cmb_af_fft.currentText()}\n"
                    f"level cal {self.level_view.sp_cal.value():+.1f} dB\n")
        self.autosave_timer.start(int(self.sp_autosave.value() * 60_000))
        _keep_awake(True)
        self.lbl_log.setText(f"logging to {d}")
        self._logline(f"logging to {d}", "#2e7d32")

    def _stop_logging(self):
        if not self.log_dir:
            return
        self.autosave_timer.stop()
        self._autosave()
        self.level_view.close_csv()
        _keep_awake(False)
        self._logline(f"logging stopped; files in {self.log_dir}", "#2e7d32")
        self.lbl_log.setText(f"last log: {self.log_dir}")
        self.log_dir = None

    def _autosave(self):
        """Save the waterfalls and level plot. Files carry the save time so earlier ones are kept."""
        if not self.log_dir:
            return
        stamp = time.strftime("%Y%m%d_%H%MZ", time.gmtime())
        tune = f"{self.sp_tune.value():.3f} kHz {self.cmb_mode.currentText()}"
        jobs = [(self.af_view.save_png, "audio", f"Audio spectrum  {tune}"),
                (self.level_view.save_png, "level", f"Signal level  {tune}")]
        if self.rf_view.isVisible():
            jobs.insert(0, (self.rf_view.save_png, "rf", f"RF spectrum  {tune}"))
        saved = []
        for fn, name, title in jobs:
            try:
                fn(os.path.join(self.log_dir, f"{name}_{stamp}.png"), title)
                saved.append(name)
            except RuntimeError:
                pass                         # nothing received yet
            except Exception as e:
                self._logline(f"autosave {name}: {e}", "#c62828")
        if saved:
            self.lbl_log.setText(f"logging to {self.log_dir}\nlast save {stamp}: {', '.join(saved)}")

    def _on_levels(self, *_):
        for v in (self.rf_view, self.af_view):
            v.auto = self.chk_autolvl.isChecked()
            v.range_db = self.sp_range.value()
            if not v.auto:
                v.levels = [self.sp_floor.value(), self.sp_floor.value() + self.sp_range.value()]
                v.dirty = True

    def _on_cmap(self, name):
        self.rf_view.set_colormap(name)
        self.af_view.set_colormap(name)
        if self.scan_win is not None:
            self.scan_win.set_colormap(name)
            self.scan_win._wf_draw()

    def _on_hd(self, *_):
        self.engine.set_hd(self.chk_hd.isChecked(), self.ed_nrsc5.text().strip() or None,
                           self.cmb_hd_prog.currentData() or 0)
        if not self.chk_hd.isChecked():
            self.lbl_hd.setText("")
        elif self.cmb_mode.currentText() != "WFM":
            self.lbl_hd.setText("Switch Mode to WFM and tune an FM station.")
        else:
            self.lbl_hd.setText("Looking for an HD Radio signal ..." if find_nrsc5(self.ed_nrsc5.text().strip() or None)
                                else "")

    def _on_sigid(self, *_):
        on = self.chk_sigid.isChecked()
        self.engine.set_sigid(on, self.cmb_sigid_win.currentData())
        if on:
            if self.sigid_win is None:
                self.sigid_win = SigIDWindow(self)
                self.sigid_win.closed.connect(self._sigid_closed)
                g = self.qs.value("sigid_geometry")
                if g:
                    self.sigid_win.restoreGeometry(g)
            self.sigid_win.clear("Listening ... (first guess after about 10 s)")
            self.sigid_win.show()
            self.sigid_win.raise_()
        elif self.sigid_win is not None:
            self.qs.setValue("sigid_geometry", self.sigid_win.saveGeometry())
            self.sigid_win.hide()

    def _sigid_closed(self):
        """The user closed the Signal ID window: that switches the feature off."""
        if self.chk_sigid.isChecked():
            self.chk_sigid.setChecked(False)

    def _sigid_retuned(self, *_):
        if self.chk_sigid.isChecked() and self.sigid_win is not None:
            self.sigid_win.clear("Retuned - listening ...")

    def _on_audio_out(self, *_):
        self.engine.set_audio_out(self.chk_audio.isChecked(), self.cmb_audio_out.currentData(),
                                  self.sl_vol.value() / 100.0)

    def _apply_gain(self, *_):
        src = self.engine.source
        if isinstance(src, sources.AirspyHFSource) and src.dev:
            src.set_gain(self.chk_hfagc.isChecked(), self.chk_agchi.isChecked(),
                         int(self.sp_att.value()), self.chk_lna.isChecked())

    def _on_decoders(self, *_):
        tone = self.sp_tone.value()
        try:
            baud, shift = float(self.cmb_baud.currentText()), float(self.cmb_shift.currentText())
        except ValueError:
            return
        cfg = {"WWVB": dict(tone_hz=tone), "WWV": {}, "DCF77": dict(tone_hz=tone), "MSF": dict(tone_hz=tone),
               "JJY": dict(tone_hz=tone), "CW": dict(tone_hz=self.sp_cwtone.value()),
               "WSPR": dict(backend=self.cmb_wspr.currentData(), wsprd_path=self.ed_wsprd.text().strip() or None,
                            deep=self.chk_deep.isChecked()),
               "FT8": {}, "FT4": {}, "NAVTEX": {},
               "RTTY": dict(baud=baud, shift=shift, polarity=self.cmb_pol.currentText()),
               "FAX": dict(lpm=float(self.cmb_lpm.currentText()), ioc=int(self.cmb_ioc.currentText()),
                           ppm=self.sp_ppm.value(), outdir=os.path.join(os.path.expanduser("~"), "sdrspec_fax"))}
        for name, chk in self.chk_dec.items():
            want = chk.isChecked()
            have = name in self.engine.decoder_cfg
            if want != have or (want and self.engine.decoder_cfg.get(name) != cfg[name]):
                self.engine.set_decoder(name, want, **cfg[name])
                if want and not have and name in self.tab_index:
                    self.tabs.setCurrentIndex(self.tab_index[name])
                if not want and name in self.text_info:
                    self.text_info[name].setText(f"{name} decoder off")
                if name == "FAX":
                    self.lbl_fax.setText(f"waiting for start tone (charts saved to {cfg['FAX']['outdir']})"
                                         if want else "fax decoder off")
                if not want and name in self.tapes:
                    self.tapes[name] = ["·"] * 60
                    self._render_tape(name)
        for name, widgets in self.tape_rows.items():
            for w_ in widgets:
                w_.setVisible(self.chk_dec[name].isChecked() or name in ("WWVB", "WWV")
                              and not any(self.chk_dec[n].isChecked() for n in ("DCF77", "MSF", "JJY")))

    def _fax_clear(self, width=None):
        self.fax_lines = []
        self.fax_img.clear()

    def _fax_save(self):
        if not self.fax_lines:
            return
        default = os.path.join(os.path.expanduser("~"), time.strftime("fax_%Y%m%d_%H%M%SZ.png", time.gmtime()))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save fax", default, "PNG (*.png)")
        if path:
            import matplotlib.image as mpimg
            mpimg.imsave(path, np.array(self.fax_lines), cmap="gray", vmin=0, vmax=255)
            self._logline(f"saved {path}")

    def _on_record(self, on):
        if not on:
            self.engine.stop_recording()
            return
        if not self.engine.running:
            return
        path = os.path.abspath(time.strftime("sdrspec_%Y%m%d_%H%M%SZ_12k.wav", time.gmtime()))
        self.engine.start_recording(path)
        self._logline(f"recording decoder audio to {path}")

    def _apply_preset(self, idx):
        pi = self.cmb_preset.itemData(idx)
        if pi is None:
            return
        if self.hop:
            self._hop_stop("a preset was chosen")
        _grp, name, p = PRESETS[pi]
        self._apply_settings(name, p)
        self.cmb_preset.setCurrentIndex(0)

    def _apply_settings(self, name, p, note="preset"):
        """Tune the receiver and set mode, decoders and display from a preset's settings."""
        if "rtty" in p:
            self.cmb_baud.setCurrentText(p["rtty"][0])
            self.cmb_shift.setCurrentText(p["rtty"][1])
        audio_only = self._kind() == self.SRC_AUDIO
        self.sp_center.blockSignals(True)
        self.sp_center.setValue(p["center"] / 1e3)
        self.sp_center.blockSignals(False)
        self.cmb_mode.blockSignals(True)
        self.cmb_mode.setCurrentText(p["mode"])
        self.cmb_mode.blockSignals(False)
        self.sp_bw.blockSignals(True)
        self.sp_bw.setValue(p["bw"])
        self.sp_bw.blockSignals(False)
        if "pitch" in p:
            self.sp_pitch.blockSignals(True)
            self.sp_pitch.setValue(p["pitch"])
            self.sp_pitch.blockSignals(False)
        self.sp_tune.blockSignals(True)
        self.sp_tune.setValue(p["tune"] / 1e3)
        self.sp_tune.blockSignals(False)
        self._update_tune_step()
        self._on_center()
        self._on_tune()
        for n, chk in self.chk_dec.items():
            chk.blockSignals(True)
            chk.setChecked(n in p["decoders"])
            chk.blockSignals(False)
        self._on_decoders()
        if "hd" in p:                       # preset that wants HD Radio decoding (program number)
            self.cmb_hd_prog.blockSignals(True)
            self.cmb_hd_prog.setCurrentIndex(int(p["hd"]))
            self.cmb_hd_prog.blockSignals(False)
            self.chk_hd.blockSignals(True)
            self.chk_hd.setChecked(True)
            self.chk_hd.blockSignals(False)
            self._on_hd()
        self.cmb_af_fft.setCurrentText(str(p.get("af_nfft", 8192)))
        if "af_range" in p:
            self.af_view.set_xrange(*p["af_range"])
        span = p.get("rf_span", 15e3)
        self.rf_view.set_xrange(p["tune"] - span, p["tune"] + span)
        self.lbl_hint.setText(f"In SDR# set: {p['sdrsharp']}" if audio_only else "")
        self._logline(f"{note}: {name}  ({p['tune'] / 1e3:.1f} kHz)" if note == "hop" else f"{note}: {name}")

    # ------------------------------------------------------------------ polling
    def _poll(self):
        e = self.engine
        tune = self.sp_tune.value() * 1e3
        while e.rf_rows:
            r = e.rf_rows.popleft()
            self.rf_view.add_row(*r)
            lo, hi = self._passband()
            lv = band_level(r[0], r[1], r[2], tune + lo, tune + hi)
            if lv:
                self.level_view.add(r[3], *lv, tune)
        while e.af_rows:
            r = e.af_rows.popleft()
            self.af_view.add_row(*r)
            if self._kind() == self.SRC_AUDIO:   # no RF spectrum: measure the visible audio band
                lo, hi = self.af_view.spec.viewRange()[0]
                lv = band_level(r[0], r[1], r[2], max(lo, 50.0), hi)
                if lv:
                    self.level_view.add(r[3], *lv, tune)
        self.rf_view.refresh()
        self.af_view.refresh()
        self.level_view.refresh()
        n = 0
        while not e.events.empty() and n < 400:
            n += 1
            name, kind, payload = e.events.get_nowait()
            self._handle_event(name, kind, payload)
        if self.fax_dirty and self.fax_lines:
            self.fax_dirty = False
            self.fax_img.setImage(np.array(self.fax_lines[-3000:]), autoLevels=False, levels=(0, 255))

    def _handle_event(self, name, kind, payload):
        if kind == "bit" and name in self.tapes:
            pos, sym, _w = payload
            tp = self.tapes[name]
            if pos is None:
                tp.pop(0)
                tp.append(sym)
            else:
                if pos == 0:
                    tp[:] = ["·"] * 60
                tp[pos] = sym
            self._render_tape(name)
        elif kind == "frame":
            err = payload.get("clock_err")
            extra = f"   [PC clock {err:+.2f} s vs signal]" if err is not None else ""
            if self.hop and self.hop["kind"] == "time":        # survey: say which frequency this came from
                extra += f"   [{self.hop['items'][self.hop['i']][0]}]"
            self._logline(f"{name:5s} {payload['text']}{extra}", "#1565c0", bold=True)
            if name in self.last_lbl:
                self.last_lbl[name].setText(f"{payload['utc']:%Y-%m-%d %H:%M} UTC")
        elif kind == "spot":
            s = payload
            r = self.tbl_spots.rowCount()
            if r > 5000:
                self.tbl_spots.removeRow(0)
                r -= 1
            self.tbl_spots.insertRow(r)
            vals = [dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d"), s["utc"], name, str(s["snr"]),
                    f"{s['dt']:.1f}", f"{s['freq_mhz']:.6f}", str(s["drift"]), s["message"]]
            for c, v in enumerate(vals):
                self.tbl_spots.setItem(r, c, QtWidgets.QTableWidgetItem(v))
            self.tbl_spots.scrollToBottom()
            if name == "WSPR":
                self._logline(f"WSPR  {s['utc']} {s['snr']:+3d} dB  {s['dt']:+.1f} s  {s['freq_mhz']:.6f} MHz  "
                              f"drift {s['drift']:+d}  {s['message']}", "#6a1b9a", bold=True)
                self._upload_spot(s)
        elif kind == "scan_seg":
            if self.scan_win is not None:
                self.scan_win.add_segment(*payload)
        elif kind == "scan_end":
            if self.scan_win is not None:
                self.scan_win.finished()
        elif kind == "fax_line":
            self.fax_lines.append(payload)
            if len(self.fax_lines) > 4000:
                self.fax_lines = self.fax_lines[-3000:]
            self.fax_dirty = True
        elif kind == "fax_clear":
            self._fax_clear()
        elif kind == "fax_saved":
            self._logline(f"FAX   chart saved: {payload}", "#2e7d32", bold=True)
            self.lbl_fax.setText(f"last chart: {payload}")
        elif kind == "message":
            self._logline(f"{name} message from station {payload['station']} ({payload['subject']}), "
                          f"no. {payload['number']}", "#00838f", bold=True)
        elif kind == "text":
            view = self.text_views.get(name)
            if view is None:
                return
            cur = view.textCursor()
            cur.movePosition(QtGui.QTextCursor.MoveOperation.End)
            cur.insertText(payload)
            view.setTextCursor(cur)
            view.ensureCursorVisible()
            if name in ("RTTY", "NAVTEX") and not self.text_info[name].text().startswith("receiving"):
                self.text_info[name].setText("receiving")
        elif kind == "info" and name == "CW":
            p = payload
            state = "copying" if p["open"] else "squelched (no signal)"
            self.lbl_cw.setText(f"{p['wpm']:4.1f} WPM   tone {p['pitch']:.0f} Hz   "
                                f"level {p['snr_db']:4.1f} dB   {state}")
        elif kind == "hd_info":
            p = payload
            who = " - ".join(x for x in (p["station"], p["artist"], p["title"]) if x)
            q = []
            if p["mer"] is not None:
                q.append(f"MER {p['mer']:.1f} dB")
            if p["ber"] is not None:
                q.append(f"BER {p['ber']:.1e}")
            if not p["synced"] and not p["hd_audio"]:
                state = "no HD signal"
            elif p["hd_audio"]:
                state = "HD Radio: digital audio"
                if p.get("filled_pct"):
                    state += f"  ({p['filled_pct']:.0f}% filled from analog)"
            else:
                state = "HD Radio locked: lining up with the analog (playing analog meanwhile)"
            self.lbl_hd.setText(f"{state}" + (f"\n{who}" if who else "") + (f"\n{'  '.join(q)}" if q else ""))
            if p["title"] and who != getattr(self, "_hd_who", None):
                self._hd_who = who
                self._logline(f"HD    {who}", "#00838f", bold=True)
        elif kind == "sigid":
            if self.chk_sigid.isChecked() and self.sigid_win is not None:
                tune = payload.get("tune_hz")
                if tune is None or abs(tune - self.sp_tune.value() * 1000.0) < 1.0:    # ignore a stale result
                    self.sigid_win.show_result(payload)
        elif kind == "status":
            self._logline(f"{name:5s} {payload}", "gray")
        elif kind == "error":
            self._logline(f"ERROR {payload}" if name == "engine" else f"{name:5s} {payload}", "#c62828")
            if name == "SigID":
                if self.sigid_win is not None and self.chk_sigid.isChecked():
                    self.sigid_win.clear(str(payload).splitlines()[0][:200])
            if name == "HD":                       # the engine has switched HD decoding off: show it
                self.chk_hd.blockSignals(True)
                self.chk_hd.setChecked(False)
                self.chk_hd.blockSignals(False)
                self.lbl_hd.setText("")
        elif kind == "eof":
            self._logline("end of file", "#2e7d32")
            if not self.chk_loop.isChecked():
                self.btn_start.setChecked(False)

    def _render_tape(self, name):
        s = "".join(self.tapes[name])
        self.tape_lbl[name].setText(" ".join(s[i:i + 10] for i in range(0, 60, 10)))

    def _logline(self, text, color="black", bold=False):
        ts = time.strftime("%H:%M:%S", time.gmtime())
        t = text.replace("&", "&amp;").replace("<", "&lt;").replace("\n", "<br>")
        if bold:
            t = f"<b>{t}</b>"
        self.log.appendHtml(f'<span style="color:gray">{ts}</span> <span style="color:{color}">{t}</span>')

    def _update_status(self):
        e = self.engine
        if not e.running or not e.source:
            self.status.setText(f"stopped    UTC {time.strftime('%H:%M:%S', time.gmtime())}")
            return
        self.status.setText(f"{e.source.describe()}   audio {e.fs_audio / 1e3:g} kS/s   "
                            f"level {e.stats['level_db']:.1f} dBFS   queue {e.q.qsize()}   "
                            f"dropped {e.stats['dropped']}   UTC {time.strftime('%H:%M:%S', time.gmtime())}")

    def _save_png(self, view, tag):
        default = time.strftime(f"sdrspec_{tag}_%Y%m%d_%H%M%SZ.png", time.gmtime())
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save spectrogram", default, "PNG (*.png)")
        if not path:
            return
        mode = self.cmb_mode.currentText()
        title = f"{'RF' if tag == 'rf' else 'Audio'} spectrogram   tune {self.sp_tune.value():.3f} kHz {mode}"
        try:
            view.save_png(path, title)
            self._logline(f"saved {path}")
        except Exception as ex:
            QtWidgets.QMessageBox.warning(self, "Save failed", str(ex))


def main(argv=None):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv if argv is None else argv)
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
