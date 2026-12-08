"""Feature registry. Add a new front-end: import it and add to FEATS."""
from .lfcc import lfcc
from .cqcc import cqcc
from .mfcc import mfcc
from .imfcc import imfcc
from .newscale import newscale

FEATS = {"lfcc": lfcc, "cqcc": cqcc, "mfcc": mfcc, "imfcc": imfcc, "newscale": newscale}