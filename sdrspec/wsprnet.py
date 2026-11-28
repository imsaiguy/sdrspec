"""Upload WSPR spots to wsprnet.org, using the same HTTP interface as WSJT-X.

One GET request per spot:  http://wsprnet.org/post?function=wspr&rcall=...&tcall=...
Uploads run on a background thread so a slow network never stalls the GUI.
"""
from __future__ import annotations

import queue
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import __version__

URL = "http://wsprnet.org/post"
VERSION = ("sdrspec" + ".".join(__version__.split(".")[:2]))[:10]
_ADDED = re.compile(r"(\d+)\s+out of\s+(\d+)\s+spot", re.I)


def valid_call(call: str) -> bool:
    c = call.strip().upper()
    return bool(re.fullmatch(r"[A-Z0-9/]{3,12}", c)) and any(ch.isdigit() for ch in c) \
        and any(ch.isalpha() for ch in c)


def valid_grid(grid: str) -> bool:
    return bool(re.fullmatch(r"[A-R]{2}[0-9]{2}([A-X]{2})?", grid.strip().upper()))


def same_station(a: str, b: str) -> bool:
    """True if two callsigns are the same station, ignoring prefixes/suffixes (PJ4/K1ABC, K1ABC/P)."""
    base = lambda c: max(c.strip().upper().strip("<>").split("/"), key=len)  # noqa: E731
    return bool(base(a)) and base(a) == base(b)


def parse_message(message: str):
    """'K1ABC FN42 37' / 'PJ4/K1ABC 37' / '<K1ABC> FN42AB 37'  ->  (call, grid, dbm) or None."""
    parts = message.split()
    try:
        if len(parts) == 3:
            call, grid, dbm = parts[0], parts[1], int(parts[2])
        elif len(parts) == 2:
            call, grid, dbm = parts[0], "", int(parts[1])
        else:
            return None
    except ValueError:
        return None
    call = call.strip("<>")
    if not call or "." in call:            # '<...>': hashed callsign not heard in the clear yet
        return None
    return call, grid, dbm


def spot_query(spot: dict, rcall: str, rgrid: str, dial_hz: float | None = None) -> dict | None:
    """Query parameters for one decoded spot, or None if the spot can't be reported."""
    msg = parse_message(spot["message"])
    if msg is None:
        return None
    call, grid, dbm = msg
    if same_station(call, rcall):          # never report hearing your own transmitter
        return None
    dial =spot.get("dial_hz", dial_hz)
    date = spot.get("date") or time.strftime("%y%m%d", time.gmtime())
    return {"function": "wspr", "rcall": rcall.strip().upper(), "rgrid": rgrid.strip().upper(),
            "rqrg": f"{(dial + 1500.0) / 1e6:.6f}", "date": date, "time": spot["utc"],
            "sig": str(int(spot["snr"])), "dt": f"{spot['dt']:.1f}", "drift": str(int(spot["drift"])),
            "tqrg": f"{spot['freq_mhz']:.6f}", "tcall": call, "tgrid": grid, "dbm": str(dbm),
            "version": VERSION, "mode": "2"}


def _http_get(url: str, timeout: float = 20.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": VERSION})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


class Uploader:
    """Background queue of spots.  ``report(kind, text)`` is called from the worker thread with
    kind 'status' or 'error'; spots decoded in the same cycle are reported in one line."""

    RETRIES, RETRY_WAIT = 3, 15.0

    def __init__(self, report, fetch=_http_get):
        self.report, self.fetch = report, fetch
        self.q: queue.Queue = queue.Queue()
        self.sent = self.failed = 0
        self._thread = None

    def submit(self, query: dict):
        self.q.put(query)
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, daemon=True, name="sdrspec-wsprnet")
            self._thread.start()

    def _loop(self):
        while True:
            try:
                batch = [self.q.get(timeout=30.0)]
            except queue.Empty:
                return                      # idle: the next submit starts a new thread
            while True:                     # gather the rest of this cycle's spots
                try:
                    batch.append(self.q.get(timeout=3.0))
                except queue.Empty:
                    break
            self._send(batch)

    def _send_one(self, q: dict) -> int:
        """Number of spots wsprnet accepted (0 = duplicate/rejected); raises on network errors."""
        body = self.fetch(URL + "?" + urllib.parse.urlencode(q))
        m = _ADDED.search(body)
        return int(m.group(1)) if m else 0

    def _send(self, batch):
        added, err = 0, None
        for i, q in enumerate(batch):
            for attempt in range(self.RETRIES):
                try:
                    added += self._send_one(q)
                    self.sent += 1
                    err = None
                    break
                except (urllib.error.URLError, OSError, ValueError) as e:
                    err = e
                    if attempt + 1 < self.RETRIES:
                        time.sleep(self.RETRY_WAIT)
            if err is not None:             # network is down: don't hammer it for every spot
                self.failed += len(batch) - i
                self.report("error", f"wsprnet.org upload failed ({err}); "
                                     f"{len(batch) - i} spot(s) not reported")
                return
        who = f"{batch[0]['rcall']} {batch[0]['rgrid']}"
        self.report("status", f"uploaded {len(batch)} spot(s) to wsprnet.org as {who}: {added} new")
