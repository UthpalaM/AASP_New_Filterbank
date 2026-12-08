import os, numpy as np, soundfile as sf
from joblib import Parallel, delayed
from tqdm import tqdm
import config as C
from features import FEATS

def _extract(path, kind):
    y, sr = sf.read(path)
    return FEATS[kind](y.astype(np.float64), sr)

def load_protocol(subset):
    utts, labels = [], []
    with open(os.path.join(C.PROT_DIR, C.CM_PROT[subset])) as f:
        for ln in f:
            p = ln.split()
            utts.append(p[1]); labels.append(1 if p[-1] == "bonafide" else 0)
    return utts, np.array(labels)

def get_feats(subset, kind):
    os.makedirs(C.CACHE, exist_ok=True)
    cf = os.path.join(C.CACHE, f"{kind}_{subset}.npy")
    utts, labels = load_protocol(subset)
    if os.path.exists(cf):
        return list(np.load(cf, allow_pickle=True)), labels
    paths = [os.path.join(C.AUDIO[subset], u + ".flac") for u in utts]
    F = Parallel(n_jobs=C.N_JOBS)(delayed(_extract)(p, kind) for p in tqdm(paths, desc=f"{kind}-{subset}"))
    arr = np.empty(len(F), dtype=object); arr[:] = F
    np.save(cf, arr, allow_pickle=True)
    return F, labels

def score_subset(subset, kind, models, batch=2000):
    """Streams features (no cache) to keep RAM low; returns LLR (bona - spoof) and labels."""
    utts, y = load_protocol(subset)
    out = []
    for i in tqdm(range(0, len(utts), batch), desc=f"{kind}-{subset}"):
        ps = [os.path.join(C.AUDIO[subset], u + ".flac") for u in utts[i:i + batch]]
        F = Parallel(n_jobs=C.N_JOBS)(delayed(_extract)(p, kind) for p in ps)
        out += [models[1].score(f) - models[0].score(f) for f in F]
    return np.array(out), y
