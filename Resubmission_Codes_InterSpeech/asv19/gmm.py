import numpy as np

class DiagGMM:
    def __init__(self, K, iters, seed=0):
        self.K, self.iters, self.rng = K, iters, np.random.default_rng(seed)

    def _logp(self, X):
        prec = 1.0 / self.var
        lp = (X ** 2) @ prec.T - 2 * X @ (self.mu * prec).T + np.sum(self.mu ** 2 * prec, 1)
        return -0.5 * lp + self.const + np.log(self.w)

    def fit(self, X, chunk=50_000):
        N, D = X.shape
        self.mu = X[self.rng.choice(N, self.K, replace=False)].astype(np.float32)
        gv = X.var(0) + 1e-6
        self.var = np.tile(gv, (self.K, 1)).astype(np.float32)
        self.w = np.full(self.K, 1.0 / self.K, np.float32)
        floor = 1e-3 * gv
        for it in range(self.iters):
            self.const = (-0.5 * (D * np.log(2 * np.pi) + np.log(self.var).sum(1))).astype(np.float32)
            Nk = np.zeros(self.K); Sx = np.zeros((self.K, D)); Sxx = np.zeros((self.K, D)); ll = 0.0
            for i in range(0, N, chunk):
                x = X[i:i + chunk]
                lp = self._logp(x)
                m = lp.max(1, keepdims=True)
                lse = m + np.log(np.exp(lp - m).sum(1, keepdims=True))
                r = np.exp(lp - lse)
                ll += lse.sum()
                Nk += r.sum(0); Sx += r.T @ x; Sxx += r.T @ (x ** 2)
            Nk = np.maximum(Nk, 1e-8)
            self.mu = (Sx / Nk[:, None]).astype(np.float32)
            self.var = np.maximum(Sxx / Nk[:, None] - self.mu ** 2, floor).astype(np.float32)
            self.w = (Nk / Nk.sum()).astype(np.float32)
            print(f"  EM {it + 1}/{self.iters}  avg loglik {ll / N:.4f}")
        self.const = (-0.5 * (D * np.log(2 * np.pi) + np.log(self.var).sum(1))).astype(np.float32)
        return self

    def score(self, X):
        lp = self._logp(X); m = lp.max(1, keepdims=True)
        return float((m[:, 0] + np.log(np.exp(lp - m).sum(1))).mean())
