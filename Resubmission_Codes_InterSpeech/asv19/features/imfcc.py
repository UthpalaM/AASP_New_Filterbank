import numpy as np
from .common import FMIN
from .mfcc import mel_edges
from .tri_cepstra import tri_cepstra

def imel_edges(n_filt, sr):
    """Inverted mel: mel spacing mirrored about sr/4 -> dense at high freq."""
    return (FMIN + sr / 2 - mel_edges(n_filt, sr))[::-1]

def imfcc(y, sr=16000, **kw):
    return tri_cepstra(y, sr, imel_edges, **kw)     # 60-dim