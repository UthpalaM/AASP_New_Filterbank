"""
Out-of-domain test: GMMs trained on ASVspoof2019 LA train -> scored on In-the-Wild.
Metrics: EER + DET curves only (one overlaid DET plot for all scales).

python3 itw_test.py                       # all scales
python3 itw_test.py lfcc mfcc newscale    # subset
python3 itw_test.py --rescore ...         # ignore cached ITW scores
"""
import os, sys, csv, pickle, numpy as np, soundfile as sf, librosa
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from joblib import Parallel, delayed
from tqdm import tqdm
import config as C
from features import FEATS
from pipeline import train_models
from metrics import compute_det_curve, compute_eer

# ------------------------- ITW settings -------------------------
ITW_ROOT = "/home/uthpala/Uthpala/Workspace/Datasets/release_in_the_wild"
AUDIO_EXT = (".wav", ".flac", ".mp3")
OUT = "itw_results"
SR = 16000
DEFAULT_KINDS = ["lfcc", "mfcc", "imfcc", "cqcc", "newscale"]
REAL_KEYS = ("real", "bona", "genuine")      # folder-name hints (folder mode)
FAKE_KEYS = ("fake", "spoof")

# ------------------------- dataset listing -------------------------
def _is_bona(s):
    s = s.strip().lower()
    return 1 if s in ("bona-fide", "bonafide", "bona_fide", "real", "genuine", "1") else 0

def list_itw():
    """Returns (paths, labels) with label 1 = bona fide, 0 = spoof.
    Mode 1: meta.csv (file,speaker,label). Mode 2: sub-folders whose names contain real/fake."""
    meta = os.path.join(ITW_ROOT, "meta.csv")
    if os.path.exists(meta):
        index = None
        paths, labels = [], []
        with open(meta, newline="") as f:
            rd = csv.DictReader(f)
            rd.fieldnames = [h.strip().lower() for h in rd.fieldnames]
            for r in rd:
                p = os.path.join(ITW_ROOT, r["file"].strip())
                if not os.path.exists(p):
                    if index is None:
                        index = {fn: os.path.join(d, fn) for d, _, fs in os.walk(ITW_ROOT) for fn in fs}
                    p = index[os.path.basename(p)]
                paths.append(p); labels.append(_is_bona(r["label"]))
        return paths, np.array(labels)
    paths, labels = [], []
    for d, _, fs in os.walk(ITW_ROOT):
        parts = os.path.relpath(d, ITW_ROOT).lower().split(os.sep)
        fake = any(k in p for p in parts for k in FAKE_KEYS)
        real = any(k in p for p in parts for k in REAL_KEYS)
        if fake == real:
            continue                              # ambiguous / root -> skip
        for fn in sorted(fs):
            if fn.lower().endswith(AUDIO_EXT):
                paths.append(os.path.join(d, fn)); labels.append(0 if fake else 1)
    if not paths:
        sys.exit(f"No labelled ITW files found under {ITW_ROOT}. Put meta.csv there or edit REAL_KEYS/FAKE_KEYS.")
    return paths, np.array(labels)

# ------------------------- scoring -------------------------
def _extract(path, kind):
    y, sr = sf.read(path)
    if y.ndim > 1: y = y.mean(1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return FEATS[kind](y.astype(np.float64), SR)

def get_models(kind):
    """Train on ASVspoof19 LA train once, then reuse from disk."""
    os.makedirs(C.CACHE, exist_ok=True)
    pk = os.path.join(C.CACHE, f"gmm_{kind}.pkl")
    if os.path.exists(pk):
        with open(pk, "rb") as f: return pickle.load(f)
    models = train_models(kind)
    with open(pk, "wb") as f: pickle.dump(models, f)
    return models

def score_itw(kind, paths, models, batch=500):
    out = []
    for i in tqdm(range(0, len(paths), batch), desc=f"itw-{kind}"):
        F = Parallel(n_jobs=C.N_JOBS)(delayed(_extract)(p, kind) for p in paths[i:i + batch])
        out += [models[1].score(f) - models[0].score(f) for f in F]
    return np.array(out)

# ------------------------- DET plot -------------------------
def plot_det(curves, fn):
    ticks = np.array([0.1, 0.5, 1, 2, 5, 10, 20, 40, 60, 80, 95]) / 100
    pr = lambda p: norm.ppf(np.clip(p, 1e-4, 1 - 1e-4))
    fig, ax = plt.subplots(figsize=(6, 6))
    for kind, (frr, far, eer) in curves.items():
        ax.plot(pr(far), pr(frr), label=f"{kind.upper()} (EER {eer * 100:.2f}%)")
    ax.plot([pr(.001), pr(.95)], [pr(.001), pr(.95)], "k:", lw=0.8)
    ax.set_xticks(pr(ticks)); ax.set_xticklabels([f"{t * 100:g}" for t in ticks])
    ax.set_yticks(pr(ticks)); ax.set_yticklabels([f"{t * 100:g}" for t in ticks])
    ax.set_xlim(pr(.001), pr(.95)); ax.set_ylim(pr(.001), pr(.95))
    ax.set_xlabel("False acceptance rate (%)"); ax.set_ylabel("False rejection rate (%)")
    ax.set_title("DET - In-the-Wild (train: ASVspoof2019 LA)")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(fn + ".png", dpi=200); fig.savefig(fn + ".pdf"); plt.close(fig)

# ------------------------- main -------------------------
if __name__ == "__main__":
    args = sys.argv[1:]
    rescore = "--rescore" in args
    kinds = [a for a in args if not a.startswith("--")] or DEFAULT_KINDS
    bad = [k for k in kinds if k not in FEATS]
    if bad: sys.exit(f"unknown feature(s) {bad}; available: {list(FEATS)}")
    os.makedirs(OUT, exist_ok=True)

    paths, y = list_itw()
    print(f"ITW: {len(paths)} files  bona-fide {int(y.sum())}  spoof {int((1 - y).sum())}")

    curves, eers = {}, {}
    for k in kinds:
        sf_ = os.path.join(OUT, f"scores_itw_{k}.txt")
        if os.path.exists(sf_) and not rescore:
            llr = np.loadtxt(sf_)
            if len(llr) != len(y): sys.exit(f"{sf_} length mismatch; rerun with --rescore")
        else:
            llr = score_itw(k, paths, get_models(k))
            np.savetxt(sf_, llr)
        bona, spoof = llr[y == 1], llr[y == 0]
        eer, _ = compute_eer(bona, spoof)
        frr, far, _ = compute_det_curve(bona, spoof)
        curves[k] = (frr, far, eer); eers[k] = eer * 100

    print(f"\n{'System':<14}{'ITW EER(%)':>12}")
    with open(os.path.join(OUT, "itw_eer.txt"), "w") as f:
        for k, e in eers.items():
            line = f"{k.upper() + '-GMM':<14}{e:>12.2f}"; print(line); f.write(line + "\n")
    plot_det(curves, os.path.join(OUT, "det_itw"))