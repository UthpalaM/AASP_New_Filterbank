"""Generic triangular-filterbank cepstra. A 'scale' = a function edges_fn(n_filt, sr) -> band edges in Hz (n_filt+2,)."""
import numpy as np
from scipy.fftpack import dct
from .common import add_deltas

def tri_fbank(edges, nfft, sr):
    bins = np.fft.rfftfreq(nfft, 1 / sr)
    n_filt = len(edges) - 2
    fb = np.zeros((n_filt, len(bins)))
    for i in range(n_filt):
        l, c, r = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    return fb

def tri_cepstra(y, sr, edges_fn, win=0.020, hop=0.010, nfft=512,
                n_filt=20, n_ceps=20, preemph=0.97):
    y = np.append(y[0], y[1:] - preemph * y[:-1])
    wl, hl = int(win * sr), int(hop * sr)
    n_fr = 1 + max(0, (len(y) - wl) // hl)
    idx = np.arange(wl)[None, :] + hl * np.arange(n_fr)[:, None]
    fr = y[np.minimum(idx, len(y) - 1)] * np.hamming(wl)
    P = np.abs(np.fft.rfft(fr, nfft)) ** 2
    fb = tri_fbank(edges_fn(n_filt, sr), nfft, sr)
    S = np.log(P @ fb.T + np.finfo(float).eps)
    c = dct(S, type=2, axis=1, norm="ortho")[:, :n_ceps]
    return add_deltas(c).astype(np.float32)
