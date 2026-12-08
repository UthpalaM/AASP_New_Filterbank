import numpy as np

def delta(x, N=2):
    """HTK-style regression delta; x: (T, D)"""
    T = len(x)
    xp = np.pad(x, ((N, N), (0, 0)), mode="edge")
    den = 2 * sum(n * n for n in range(1, N + 1))
    return sum(n * (xp[N + n:N + n + T] - xp[N - n:N - n + T]) for n in range(1, N + 1)) / den

def add_deltas(c):
    d1 = delta(c); d2 = delta(d1)
    return np.hstack([c, d1, d2])

FMIN = 30.0
