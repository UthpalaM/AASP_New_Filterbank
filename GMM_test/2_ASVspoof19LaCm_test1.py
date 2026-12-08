"""
ASVspoof 2019 LA CM baselines: LFCC-GMM and CQCC-GMM
Outputs: Dev/Eval min t-DCF and EER (%)
pip install numpy scipy soundfile librosa joblib tqdm
"""
# nohup python3 asv19_baselines.py lfcc cqcc > log.txt 2>&1 &.
# nohup python3 asv19_baselines.py lfcc > log_lfcc.txt 2>&1 &

import os, sys, numpy as np, soundfile as sf, librosa
from scipy.fftpack import dct
from scipy.interpolate import CubicSpline
from joblib import Parallel, delayed
from tqdm import tqdm

# ------------------------- paths -------------------------
# ROOT = r"D:\Resubmission-FBC\Random_work\May-1\AASP_Deepfake_Bessel\Datasets\LA\LA"
ROOT = "/home/uthpala/Uthpala/Workspace/Datasets/LA/"
AUDIO = {s: os.path.join(ROOT, f"ASVspoof2019_LA_{s}", "flac") for s in ("train", "dev", "eval")}
PROT_DIR = os.path.join(ROOT, "ASVspoof2019_LA_cm_protocols")
CM_PROT = {"train": "ASVspoof2019.LA.cm.train.trn.txt",
           "dev":   "ASVspoof2019.LA.cm.dev.trl.txt",
           "eval":  "ASVspoof2019.LA.cm.eval.trl.txt"}
ASV_DIR = os.path.join(ROOT, "ASVspoof2019_LA_asv_scores")
ASV_SCORES = {"dev":  "ASVspoof2019.LA.asv.dev.gi.trl.scores.txt",
              "eval": "ASVspoof2019.LA.asv.eval.gi.trl.scores.txt"}
CACHE = "feat_cache"
N_JOBS = -2

# ------------------------- config -------------------------
N_MIX = 512          # GMM components (baseline)
EM_ITERS = 10
MAX_TRAIN_FRAMES = 3_000_000   # e.g. 3_000_000 to subsample spoof frames if RAM/time is an issue
SEED = 0
# t-DCF cost model (ASVspoof 2019)
COST = dict(Pspoof=0.05, Cmiss_asv=1, Cfa_asv=10, Cmiss_cm=1, Cfa_cm=10)
COST["Ptar"] = (1 - COST["Pspoof"]) * 0.99
COST["Pnon"] = (1 - COST["Pspoof"]) * 0.01

# ------------------------- features -------------------------
def delta(x, N=2):
    """HTK-style regression delta; x: (T, D)"""
    T = len(x)
    xp = np.pad(x, ((N, N), (0, 0)), mode="edge")
    den = 2 * sum(n * n for n in range(1, N + 1))
    return sum(n * (xp[N + n:N + n + T] - xp[N - n:N - n + T]) for n in range(1, N + 1)) / den

def add_deltas(c):
    d1 = delta(c); d2 = delta(d1)
    return np.hstack([c, d1, d2])

def lfcc(y, sr=16000, win=0.020, hop=0.010, nfft=512, n_filt=20, n_ceps=20, preemph=0.97):
    y = np.append(y[0], y[1:] - preemph * y[:-1])
    wl, hl = int(win * sr), int(hop * sr)
    n_fr = 1 + max(0, (len(y) - wl) // hl)
    idx = np.arange(wl)[None, :] + hl * np.arange(n_fr)[:, None]
    fr = y[np.minimum(idx, len(y) - 1)] * np.hamming(wl)
    P = np.abs(np.fft.rfft(fr, nfft)) ** 2
    # linear triangular filterbank 0 - sr/2
    edges = np.linspace(0, sr / 2, n_filt + 2)
    bins = np.fft.rfftfreq(nfft, 1 / sr)
    fb = np.zeros((n_filt, len(bins)))
    for i in range(n_filt):
        l, c, r = edges[i], edges[i + 1], edges[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    S = np.log(P @ fb.T + np.finfo(float).eps)
    c = dct(S, type=2, axis=1, norm="ortho")[:, :n_ceps]
    return add_deltas(c).astype(np.float32)           # 60-dim

def cqcc(y, sr=16000, B=96, n_oct=9, d=16, n_ceps=30):
    fmax = sr / 2; fmin = fmax / 2 ** n_oct            # ~15.6 Hz
    hop = 2 ** (n_oct - 1)                             # librosa constraint (256 samples)
    C = librosa.cqt(y, sr=sr, hop_length=hop, fmin=fmin, n_bins=B * n_oct,
                    bins_per_octave=B, filter_scale=1.0)
    L = np.log(np.abs(C).T ** 2 + np.finfo(float).eps)  # (T, 864)
    fk = fmin * 2 ** (np.arange(B * n_oct) / B)
    # uniform resampling: d linear samples in the first octave
    flin = np.arange(fk[0], fk[-1], fmin / d)
    Lu = CubicSpline(fk, L, axis=1)(flin)
    c = dct(Lu, type=2, axis=1, norm="ortho")[:, :n_ceps]  # c0 + 29
    return add_deltas(c).astype(np.float32)            # 90-dim

FEATS = {"lfcc": lfcc, "cqcc": cqcc}

def _extract(path, kind):
    y, sr = sf.read(path); 
    return FEATS[kind](y.astype(np.float64), sr)

def load_protocol(subset):
    utts, labels = [], []
    with open(os.path.join(PROT_DIR, CM_PROT[subset])) as f:
        for ln in f:
            p = ln.split()
            utts.append(p[1]); labels.append(1 if p[-1] == "bonafide" else 0)
    return utts, np.array(labels)

def get_feats(subset, kind):
    os.makedirs(CACHE, exist_ok=True)
    cf = os.path.join(CACHE, f"{kind}_{subset}.npy")
    utts, labels = load_protocol(subset)
    if os.path.exists(cf):
        return list(np.load(cf, allow_pickle=True)), labels
    paths = [os.path.join(AUDIO[subset], u + ".flac") for u in utts]
    F = Parallel(n_jobs=N_JOBS)(delayed(_extract)(p, kind) for p in tqdm(paths, desc=f"{kind}-{subset}"))
    arr = np.empty(len(F), dtype=object); arr[:] = F
    np.save(cf, arr, allow_pickle=True)
    return F, labels

# ------------------------- chunked diagonal GMM -------------------------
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

def score_subset(subset, kind, models, batch=2000):
    utts, y = load_protocol(subset)
    out = []
    for i in tqdm(range(0, len(utts), batch), desc=f"{kind}-{subset}"):
        ps = [os.path.join(AUDIO[subset], u + ".flac") for u in utts[i:i + batch]]
        F = Parallel(n_jobs=N_JOBS)(delayed(_extract)(p, kind) for p in ps)
        out += [models[1].score(f) - models[0].score(f) for f in F]
    return np.array(out), y
# ------------------------- metrics (official ASVspoof 2019 eval logic) -------------------------
def compute_det_curve(tar, non):
    n = tar.size + non.size
    s = np.concatenate((tar, non))
    lab = np.concatenate((np.ones(tar.size), np.zeros(non.size)))
    ix = np.argsort(s, kind="mergesort"); lab = lab[ix]
    tcs = np.cumsum(lab)
    ncs = non.size - (np.arange(1, n + 1) - tcs)
    frr = np.concatenate(([0], tcs / tar.size))
    far = np.concatenate(([1], ncs / non.size))
    thr = np.concatenate(([s[ix[0]] - 0.001], s[ix]))
    return frr, far, thr

def compute_eer(tar, non):
    frr, far, thr = compute_det_curve(tar, non)
    i = np.argmin(np.abs(frr - far))
    return np.mean((frr[i], far[i])), thr[i]

def min_tdcf(bona_cm, spoof_cm, Pfa_asv, Pmiss_asv, Pmiss_spoof_asv, c=COST):
    Pmiss_cm, Pfa_cm, thr = compute_det_curve(bona_cm, spoof_cm)
    C1 = c["Ptar"] * (c["Cmiss_cm"] - c["Cmiss_asv"] * Pmiss_asv) - c["Pnon"] * c["Cfa_asv"] * Pfa_asv
    C2 = c["Cfa_cm"] * c["Pspoof"] * (1 - Pmiss_spoof_asv)
    t = (C1 * Pmiss_cm + C2 * Pfa_cm) / np.minimum(C1, C2)
    return t.min()

def asv_params(subset):
    tar, non, spf = [], [], []
    with open(os.path.join(ASV_DIR, ASV_SCORES[subset])) as f:
        for ln in f:
            p = ln.split(); sc = float(p[-1])
            if "target" in p[:-1]: tar.append(sc)
            elif "nontarget" in p[:-1]: non.append(sc)
            elif "spoof" in p[:-1]: spf.append(sc)
    tar, non, spf = map(np.array, (tar, non, spf))
    _, thr = compute_eer(tar, non)
    return (np.mean(non >= thr), np.mean(tar < thr), np.mean(spf < thr))  # Pfa, Pmiss, Pmiss_spoof

# ------------------------- main -------------------------
def run(kind):
    rng = np.random.default_rng(SEED)
    Ftr, ytr = get_feats("train", kind)
    models = {}
    for lab, name in ((1, "bonafide"), (0, "spoof")):
        X = np.vstack([f for f, l in zip(Ftr, ytr) if l == lab])
        if MAX_TRAIN_FRAMES and len(X) > MAX_TRAIN_FRAMES:
            X = X[rng.choice(len(X), MAX_TRAIN_FRAMES, replace=False)]
        print(f"[{kind}] training {name} GMM on {X.shape}")
        models[lab] = DiagGMM(N_MIX, EM_ITERS, SEED).fit(X)
    del Ftr

    res = {}
    for subset in ("dev", "eval"):
        # F, y = get_feats(subset, kind)
        # llr = np.array([models[1].score(f) - models[0].score(f) for f in tqdm(F, desc=f"score-{subset}")])
        llr, y = score_subset(subset, kind, models)
        np.savetxt(f"scores_{kind}_{subset}.txt", llr)
        bona, spoof = llr[y == 1], llr[y == 0]
        eer, _ = compute_eer(bona, spoof)
        pfa, pmiss, pmiss_sp = asv_params(subset)
        res[subset] = (min_tdcf(bona, spoof, pfa, pmiss, pmiss_sp), eer * 100)
    return res

if __name__ == "__main__":
    kinds = sys.argv[1:] or ["lfcc", "cqcc"]
    print(f"{'System':<10}{'Dev min t-DCF':>15}{'Dev EER(%)':>12}{'Eval min t-DCF':>16}{'Eval EER(%)':>13}")
    for k in kinds:
        r = run(k)
        print(f"{k.upper()+'-GMM':<10}{r['dev'][0]:>15.4f}{r['dev'][1]:>12.2f}{r['eval'][0]:>16.4f}{r['eval'][1]:>13.2f}")