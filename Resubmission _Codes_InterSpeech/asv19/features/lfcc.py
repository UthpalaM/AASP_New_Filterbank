import numpy as np
from .common import FMIN
from .tri_cepstra import tri_cepstra

def linear_edges(n_filt, sr):
    return np.linspace(FMIN, sr / 2, n_filt + 2)

def lfcc(y, sr=16000, **kw):
    return tri_cepstra(y, sr, linear_edges, **kw)      # 60-dim
