import numpy as np
from scipy.special import jv, jn_zeros
from functools import lru_cache

num_coeff = 400
window_size = 400


@lru_cache(maxsize=4)
def _get_phi(fs, frame_len=window_size, n_coeff=num_coeff):
    t = np.linspace(0, frame_len / fs, frame_len, dtype=np.float64)
    a_t = t[-1]
    dt = t[1] - t[0]

    roots = jn_zeros(1, n_coeff)
    norm_factor = 2.0 / (a_t**2 * jv(0, roots)**2)

    w = dt * np.ones(frame_len)
    w[0] /= 2
    w[-1] /= 2
    tw = (t * w).astype(np.float32)          # fold weighting into t once

    Bt = np.outer(roots / a_t, t)
    Phi = norm_factor[:, np.newaxis] * (jv(1, Bt) * tw[np.newaxis, :])
    return Phi.astype(np.float32)            # (num_coeff, frame_len), cached per fs


def calculate_fbc_matrix(x, fs):
    x = np.asarray(x, dtype=np.float32).flatten()
    frame_len = window_size
    hop_len = window_size // 2

    starts = np.arange(0, len(x) - frame_len + 1, hop_len)
    num_frames = len(starts)

    Phi = _get_phi(fs)                        # built once per fs, reused across all files/workers
    window = np.hamming(frame_len).astype(np.float32)

    X = np.empty((frame_len, num_frames), dtype=np.float32)
    for f, s in enumerate(starts):
        X[:, f] = x[s:s + frame_len] * window

    return Phi @ X