"""Hill-function warped triangular filterbank scale ("myscale")."""
import numpy as np
from .common import FMIN
from .tri_cepstra import tri_cepstra

def hill(p, x):
    x = np.asarray(x, dtype=np.float32)
    return p[0] + (p[1] - p[0]) / (1 + (p[2] / np.maximum(x, np.finfo(np.float32).eps)) ** p[3])


def newscale_edges(n_filters, fs):
    """n_filters+2 boundary/center frequencies via the Hill-function warping.

    Matches the finalized MATLAB version:
        p = [20, fs, 1, 2];
        edges = min(hillFn(p, linspace(0, 1, nFilt+2)), fs/2);
        edges(1) = 0;
    """
    p = [20, fs, 1, 2]
    u_marks = np.linspace(0, 1, n_filters + 2)
    edges = np.minimum(hill(p, u_marks), fs / 2.0)
    edges[0] = FMIN
    return edges.astype(np.float64)


def newscale(y, sr=16000, **kw):
    return tri_cepstra(y, sr, newscale_edges, **kw)     # 60-dim