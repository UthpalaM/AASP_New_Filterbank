import os, pickle, numpy as np
import config as C
from dataio import get_feats, score_subset
from gmm import DiagGMM
from metrics import compute_eer, min_tdcf, asv_params

def train_models(kind):
    rng = np.random.default_rng(C.SEED)
    Ftr, ytr = get_feats("train", kind)
    models = {}
    for lab, name in ((1, "bonafide"), (0, "spoof")):
        X = np.vstack([f for f, l in zip(Ftr, ytr) if l == lab])
        if C.MAX_TRAIN_FRAMES and len(X) > C.MAX_TRAIN_FRAMES:
            X = X[rng.choice(len(X), C.MAX_TRAIN_FRAMES, replace=False)]
        print(f"[{kind}] training {name} GMM on {X.shape}")
        models[lab] = DiagGMM(C.N_MIX, C.EM_ITERS, C.SEED).fit(X)
    return models

def get_models(kind):
    """Train on ASVspoof19 LA train once, then reuse from disk (shared by main.py and itw_test.py)."""
    os.makedirs(C.CACHE, exist_ok=True)
    pk = os.path.join(C.CACHE, f"gmm_{kind}.pkl")
    if os.path.exists(pk):
        with open(pk, "rb") as f: return pickle.load(f)
    models = train_models(kind)
    with open(pk, "wb") as f: pickle.dump(models, f)
    return models

def evaluate(kind, models):
    res = {}
    for subset in ("dev", "eval"):
        llr, y = score_subset(subset, kind, models)
        np.savetxt(os.path.join(C.OUT_DIR, f"scores_{kind}_{subset}.txt"), llr)
        bona, spoof = llr[y == 1], llr[y == 0]
        eer, _ = compute_eer(bona, spoof)
        pfa, pmiss, pmiss_sp = asv_params(subset)
        res[subset] = (min_tdcf(bona, spoof, pfa, pmiss, pmiss_sp), eer * 100)
    return res

def run(kind):
    return evaluate(kind, get_models(kind))