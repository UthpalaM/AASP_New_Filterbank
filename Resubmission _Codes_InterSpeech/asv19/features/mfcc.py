import numpy as np
from .common import FMIN
from .tri_cepstra import tri_cepstra

def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

def mel_edges(n_filt, sr):
    return mel2hz(np.linspace(hz2mel(FMIN), hz2mel(sr / 2), n_filt + 2))

def mfcc(y, sr=16000, **kw):
    return tri_cepstra(y, sr, mel_edges, **kw)      # 60-dim