import numpy as np, librosa
from scipy.fftpack import dct
from scipy.interpolate import CubicSpline
from .common import add_deltas

def cqcc(y, sr=16000, B=96, n_oct=9, d=16, n_ceps=30):
    fmax = sr / 2; fmin = fmax / 2 ** n_oct            # ~15.6 Hz
    hop = 2 ** (n_oct - 1)                             # librosa constraint (256 samples)
    C = librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=B * n_oct,
                    bins_per_octave=B, filter_scale=1.0)
    L = np.log(np.abs(C).T ** 2 + np.finfo(float).eps)  # (T, 864)
    fk = fmin * 2 ** (np.arange(B * n_oct) / B)
    flin = np.arange(fk[0], fk[-1], fmin / d)
    Lu = CubicSpline(fk, L, axis=1)(flin)
    c = dct(Lu, type=2, axis=1, norm="ortho")[:, :n_ceps]
    return add_deltas(c).astype(np.float32)            # 90-dim
