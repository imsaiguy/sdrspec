from .cw import CWDecoder
from .fsk import NavtexDecoder, RTTYDecoder
from .ft8 import FTxDecoder
from .lftime import DCF77Decoder, JJYDecoder, MSFDecoder
from .wefax import WefaxDecoder
from .wspr import WsprDecoder, find_wsprd
from .wwv import WWVDecoder
from .wwvb import WWVBDecoder

DECODERS = ("WWVB", "WWV", "DCF77", "MSF", "JJY", "WSPR", "FT8", "FT4", "CW", "RTTY", "NAVTEX", "FAX")


def make_decoder(name: str, emit, fs: float, dial_getter, **kw):
    if name == "WSPR":
        return WsprDecoder(emit, dial_getter, fs, **kw)
    if name in ("FT8", "FT4"):
        return FTxDecoder(emit, dial_getter, fs, mode=name, **kw)
    cls = {"WWVB": WWVBDecoder, "WWV": WWVDecoder, "DCF77": DCF77Decoder, "MSF": MSFDecoder,
           "JJY": JJYDecoder, "CW": CWDecoder, "RTTY": RTTYDecoder, "NAVTEX": NavtexDecoder,
           "FAX": WefaxDecoder}[name]
    return cls(emit, fs, **kw)


__all__ = ["make_decoder", "find_wsprd", "DECODERS", "CWDecoder", "WWVBDecoder", "WWVDecoder",
           "WsprDecoder", "DCF77Decoder", "MSFDecoder", "JJYDecoder", "RTTYDecoder", "NavtexDecoder",
           "WefaxDecoder", "FTxDecoder"]
