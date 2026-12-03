import os
import gc
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")  # non-interactive: never opens a blocking window
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# --------------------------------------------------------------- ASVspoof2019 LA config
# Edit these to your local layout. Labels come from the protocol text files,
# not from folder structure.
ASVSPOOF_BASE = r"D:\Resubmission-FBC\Random_work\May-1\AASP_Deepfake_Bessel\Datasets\LA\LA"

ASVSPOOF_TRAIN_AUDIO_DIR = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_train", "flac")
ASVSPOOF_EVAL_AUDIO_DIR  = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_eval", "flac")

ASVSPOOF_PROTOCOL_DIR = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_cm_protocols")
ASVSPOOF_TRAIN_PROTOCOL = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.train.trn.txt")
ASVSPOOF_EVAL_PROTOCOL  = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.eval.trl.txt")

ASVSPOOF_AUDIO_EXT = ".flac"

# Use half of each split (stratified by bonafide/spoof so the class ratio
# is preserved) — set to 1.0 to use the full dataset.
DATASET_FRACTION = 1

# NOTE: unlike the CNN version, SVM/LogReg have no iterative training loop
# that needs a validation-based stopping criterion, so the dev split isn't
# loaded here — models are fit on train and reported on eval only.
_SPLIT_AUDIO_DIRS = {
    "train": ASVSPOOF_TRAIN_AUDIO_DIR,
    "eval": ASVSPOOF_EVAL_AUDIO_DIR,
}
_SPLIT_PROTOCOLS = {
    "train": ASVSPOOF_TRAIN_PROTOCOL,
    "eval": ASVSPOOF_EVAL_PROTOCOL,
}

# ASV error rates for the ASV system paired with the CM — required for
# min-tDCF, NOT a property of the CM itself. The values below are the
# commonly-cited ASVspoof2019 LA eval-set baseline ASV operating point.
# Verify against the official ASVspoof2019 tDCF toolkit / evaluation plan,
# or replace with your own ASV system's measured error rates, before
# reporting min-tDCF numbers from this script.
ASV_PFA = 0.0344
ASV_PMISS = 0.0148
ASV_PMISS_SPOOF = 0.0


def load_and_normalize(path, fs):
    x, _ = librosa.load(path, sr=fs, mono=True)
    x = x - np.mean(x)
    x = x / np.max(np.abs(x))
    return x


# --------------------------------------------------------------- ASVspoof protocol
def load_asvspoof_protocol(protocol_path, fraction=1.0, seed=42):
    """ASVspoof2019 LA protocol format (space-separated):
        speaker_id  filename  -  system_id  key
    key is 'bonafide' or 'spoof'. Returns (files, labels_int) in protocol
    file order, label 0 = bonafide, 1 = spoof.

    fraction < 1.0 subsamples stratified by label (so the bonafide/spoof
    ratio is preserved), with a fixed seed for reproducibility."""
    files, labels = [], []
    with open(protocol_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            filename, key = parts[1], parts[4]
            files.append(filename)
            labels.append(0 if key == "bonafide" else 1)

    if fraction < 1.0:
        files, labels = _stratified_subsample(files, labels, fraction, seed)

    return files, labels


def _stratified_subsample(files, labels, fraction, seed):
    rng = np.random.RandomState(seed)
    files_arr = np.array(files)
    labels_arr = np.array(labels)
    keep_idx = []
    for c in np.unique(labels_arr):
        idx = np.where(labels_arr == c)[0]
        n_keep = max(1, int(round(len(idx) * fraction)))
        chosen = rng.choice(idx, size=n_keep, replace=False)
        keep_idx.append(chosen)
    keep_idx = np.sort(np.concatenate(keep_idx))
    return files_arr[keep_idx].tolist(), labels_arr[keep_idx].tolist()


# --------------------------------------------------------------- mel scale
def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_edges(n_filters, fs, f_min=20.0, f_max=None):
    """n_filters+2 boundary/center frequencies equally spaced on the mel scale,
    restricted to [f_min, f_max] (f_max defaults to Nyquist)."""
    f_max = f_max if f_max is not None else fs / 2.0
    m_min, m_max = hz_to_mel(f_min), hz_to_mel(f_max)
    m_marks = np.linspace(m_min, m_max, n_filters + 2)
    return mel_to_hz(m_marks)


# ------------------------------------------------------------ "my" scale
def hill(p, x):
    x = np.asarray(x, dtype=np.float32)
    return p[0] + (p[1] - p[0]) / (1 + (p[2] / np.maximum(x, np.finfo(np.float32).eps)) ** p[3])


def myscale_edges(n_filters, fs, f_max=None):
    """n_filters+2 boundary/center frequencies via the Hill-function warping,
    restricted to [0, f_max] (f_max defaults to Nyquist).

    Matches the finalized MATLAB version:
        p = [20, fs, 1, 2];
        edges = min(hillFn(p, linspace(0, 1, nFilt+2)), fs/2);
        edges(1) = 0;
    with an extra cap at f_max when a restricted range is requested.
    """
    p = [20, fs, 1, 2]
    u_marks = np.linspace(0, 1, n_filters + 2)
    edges = np.minimum(hill(p, u_marks), fs / 2.0)
    if f_max is not None:
        edges = np.minimum(edges, f_max)
    edges[0] = 0.0
    return edges


# ---------------------------------------------------------- triangular filter
def triangular_filterbank(edge_freqs, n_freq_bins, fs):
    """Build a triangular (mel-style) filterbank (n_filters x n_freq_bins)
    from a length (n_filters+2) array of boundary+center frequencies in Hz."""
    freqs = np.linspace(0, fs / 2, n_freq_bins)
    n_filters = len(edge_freqs) - 2
    fb = np.zeros((n_filters, n_freq_bins), dtype=np.float32)

    for k in range(n_filters):
        f_left, f_center, f_right = edge_freqs[k], edge_freqs[k + 1], edge_freqs[k + 2]
        rising = (freqs >= f_left) & (freqs <= f_center)
        falling = (freqs > f_center) & (freqs <= f_right)
        if f_center > f_left:
            fb[k, rising] = (freqs[rising] - f_left) / (f_center - f_left)
        if f_right > f_center:
            fb[k, falling] = (f_right - freqs[falling]) / (f_right - f_center)

    return fb


# ----------------------------------------------------------------- unified dispatcher
def build_filterbank(fs, n_freq_bins, n_filters=40, scale="mel", f_max=None):
    """scale: 'mel' (triangular) or 'myscale' (triangular, hill-warped).
    f_max restricts filter coverage to [0, f_max] Hz (defaults to Nyquist)."""
    if scale == "mel":
        return triangular_filterbank(mel_edges(n_filters, fs, f_max=f_max), n_freq_bins, fs)
    elif scale == "myscale":
        return triangular_filterbank(myscale_edges(n_filters, fs, f_max=f_max), n_freq_bins, fs)
    else:
        raise ValueError(f"Unknown scale '{scale}'")


# ----------------------------------------------------------- STFT features (filterbank applied in-worker)
def _stft_filtered_worker(args):
    f, fs, n_fft, hop_length, filterbank = args
    x = load_and_normalize(f, fs)
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length, window="hamming")).astype(np.float32, copy=False)
    del x
    filtered = filterbank @ S            # reduce to n_filters x frames immediately
    del S
    db = 20 * np.log10(np.abs(filtered) + np.finfo(np.float32).eps).astype(np.float32, copy=False)
    return db


def get_stft_filtered_matrices_from_paths(paths, fs, filterbank, n_fft, hop_length, n_workers=None):
    n_workers = n_workers or min(4, max(1, cpu_count() - 1))
    args = [(p, fs, n_fft, hop_length, filterbank) for p in paths]
    with Pool(n_workers) as pool:
        matrices = list(tqdm(pool.imap(_stft_filtered_worker, args, chunksize=32),
                              total=len(paths), desc="STFT+filter"))
    gc.collect()
    return matrices


# ---------------------------------------------------------------- EER
def compute_eer(labels, scores):
    """labels: 0/1 array (1 = spoof/positive class); scores: higher => more 'spoof'."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


# ---------------------------------------------------------------- t-DCF (ASVspoof2019 LA)
def compute_det_curve(target_scores, nontarget_scores):
    """target_scores: bonafide CM scores, higher = more bonafide-like.
    nontarget_scores: spoof CM scores, same score direction.
    Returns (Pmiss, Pfa, thresholds) swept over all observed scores —
    Pmiss = fraction of bonafide rejected, Pfa = fraction of spoof accepted."""
    target_scores = np.asarray(target_scores)
    nontarget_scores = np.asarray(nontarget_scores)
    n_target = target_scores.size
    n_nontarget = nontarget_scores.size

    all_scores = np.concatenate((target_scores, nontarget_scores))
    all_labels = np.concatenate((np.ones(n_target), np.zeros(n_nontarget)))

    order = np.argsort(all_scores, kind="mergesort")
    sorted_labels = all_labels[order]
    sorted_scores = all_scores[order]

    cum_target = np.cumsum(sorted_labels)
    cum_nontarget = np.cumsum(1 - sorted_labels)

    pmiss = np.concatenate(([0.0], cum_target / n_target))
    pfa = np.concatenate(([1.0], 1.0 - cum_nontarget / n_nontarget))
    thresholds = np.concatenate(([sorted_scores[0] - 1e-6], sorted_scores))

    return pmiss, pfa, thresholds


def compute_min_tdcf(bonafide_scores, spoof_scores,
                      Pfa_asv=ASV_PFA, Pmiss_asv=ASV_PMISS, Pmiss_spoof_asv=ASV_PMISS_SPOOF,
                      cost_model=None):
    """Minimum normalized t-DCF (Kinnunen et al. 2018; ASVspoof2019 evaluation
    plan). bonafide_scores/spoof_scores: CM scores, higher = more bonafide-like.

    Pfa_asv/Pmiss_asv/Pmiss_spoof_asv are properties of the ASV system paired
    with this CM, not of the CM itself — see the module-level comment on
    ASV_PFA/ASV_PMISS/ASV_PMISS_SPOOF above for what these defaults are and
    why you should verify them for your setup."""
    if cost_model is None:
        cost_model = {
            "Pspoof": 0.05,
            "Ptar": 0.95 * 0.99,
            "Pnon": 0.95 * 0.01,
            "Cmiss_cm": 1,
            "Cfa_cm": 10,
            "Cmiss_asv": 1,
            "Cfa_asv": 10,
        }

    pmiss_cm, pfa_cm, _ = compute_det_curve(bonafide_scores, spoof_scores)

    C1 = cost_model["Ptar"] * (cost_model["Cmiss_cm"] - cost_model["Cmiss_asv"] * Pmiss_asv) - \
         cost_model["Pnon"] * cost_model["Cfa_asv"] * Pfa_asv
    C2 = cost_model["Cfa_cm"] * cost_model["Pspoof"] * (1 - Pmiss_spoof_asv)

    if C1 < 0 or C2 < 0:
        raise ValueError(
            "Negative tDCF cost weights — check ASV error rates / cost model "
            "(C1={:.4f}, C2={:.4f}).".format(C1, C2)
        )

    tdcf = C1 * pmiss_cm + C2 * pfa_cm
    tdcf_norm = tdcf / min(C1, C2)

    return float(np.min(tdcf_norm))


# ------------------------------------------------------- fixed-length pooling
def spec_to_feature_vector(spec):
    """Collapse a (n_filters, n_frames) spectrogram into a fixed-length
    feature vector via per-filter mean + std over time (frame-count-invariant,
    unlike flattening)."""
    s = np.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)
    mean = s.mean(axis=1)
    std = s.std(axis=1)
    return np.concatenate([mean, std]).astype(np.float32)


# --------------------------------------------------------------- feature loading per split
def load_dataset_split(split, scale, n_filters, fs, freq_max, fraction=DATASET_FRACTION):
    """split: 'train' or 'eval'. freq_max restricts filterbank coverage to
    [0, freq_max] Hz. Returns (db_specs, labels_int) for that ASVspoof2019
    LA partition. The filterbank is built once up front and applied inside
    each worker, so only the reduced (n_filters x frames) matrix is ever
    held for each file — never the full-resolution spectrogram."""
    files, labels_int = load_asvspoof_protocol(_SPLIT_PROTOCOLS[split], fraction=fraction)
    paths = [os.path.join(_SPLIT_AUDIO_DIRS[split], f + ASVSPOOF_AUDIO_EXT) for f in files]

    n_fft = round(0.025 * fs)
    hop_length = n_fft // 2
    n_freq_bins = n_fft // 2 + 1
    filterbank = build_filterbank(fs, n_freq_bins, n_filters=n_filters, scale=scale, f_max=freq_max)
    db_specs = get_stft_filtered_matrices_from_paths(paths, fs, filterbank, n_fft, hop_length)

    return db_specs, labels_int


# --------------------------------------------------------------- train / eval (SVM + LogReg)
def train_and_evaluate(train_specs, train_labels, eval_specs, eval_labels,
                        title="clf", cm_save_dir="."):
    """Trains LinearSVC and LogisticRegression on pooled train features,
    reports accuracy, EER, min-tDCF, and confusion matrix (bonafide/spoof)
    for each, evaluated on the ASVspoof eval partition only."""
    print(f"\n===== {title} =====")

    X_train = np.stack([spec_to_feature_vector(s) for s in train_specs])
    y_train = np.array(train_labels)
    X_eval = np.stack([spec_to_feature_vector(s) for s in eval_specs])
    y_eval = np.array(eval_labels)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_eval = scaler.transform(X_eval)

    results = {}

    def _finalize(name, clf):
        preds = clf.predict(X_eval)
        scores = clf.predict_proba(X_eval)[:, 1]  # P(spoof)
        acc = accuracy_score(y_eval, preds)
        eer = compute_eer(y_eval, scores)

        bonafide_dir = 1.0 - scores  # higher => more bonafide-like
        bona_scores = bonafide_dir[y_eval == 0]
        spoof_scores = bonafide_dir[y_eval == 1]
        tdcf = compute_min_tdcf(bona_scores, spoof_scores)

        cm = confusion_matrix(y_eval, preds)
        print(f"{name:8s} -> EVAL acc: {acc:.4f}  EER: {eer*100:.2f}%  min-tDCF: {tdcf:.4f}")

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['bonafide', 'spoof'])
        fig, ax = plt.subplots()
        disp.plot(cmap='Blues', ax=ax)
        ax.set_title(f'{title} — {name} Confusion Matrix (eval)')
        fig.savefig(os.path.join(cm_save_dir, f"cm_{title.replace(' ', '_').replace('/', '-')}_{name}.png"),
                    bbox_inches='tight')
        plt.close(fig)

        return {"acc": acc, "eer": eer, "tdcf": tdcf, "cm": cm}

    base_svm = LinearSVC(class_weight="balanced", random_state=42, max_iter=10000)
    svm = CalibratedClassifierCV(base_svm, cv=3)
    svm.fit(X_train, y_train)
    results["svm"] = _finalize("svm", svm)

    lr = LogisticRegression(class_weight="balanced", max_iter=10000, random_state=42)
    lr.fit(X_train, y_train)
    results["logreg"] = _finalize("logreg", lr)

    return results


# --------------------------------------------------------------- experiment
def run_experiment(scale, freq_max, n_filters=40, fs=16000):
    """scale: 'mel' or 'myscale'. freq_max restricts filterbank
    coverage to [0, freq_max] Hz. Loads ASVspoof2019 LA train + eval
    partitions, fits SVM/LogReg on train, reports EER/min-tDCF on eval only.
    """
    train_specs, train_labels = load_dataset_split("train", scale, n_filters, fs, freq_max)
    eval_specs, eval_labels = load_dataset_split("eval", scale, n_filters, fs, freq_max)

    clf_results = train_and_evaluate(train_specs, train_labels, eval_specs, eval_labels,
                                      title=f"{scale}_0-{freq_max // 1000}kHz (dB)")
    del train_specs, eval_specs
    gc.collect()

    return {"scale": scale, "freq_max": freq_max, "clf_results": clf_results}


def _write_result(fh, result):
    tag = f"[{result['scale']} / 0-{result['freq_max'] // 1000}kHz]"
    fh.write(f"\n{tag}\n")
    for clf_name, res in result["clf_results"].items():
        fh.write(f"\n  -- {clf_name} --\n")
        fh.write(f"  final accuracy: {res['acc']:.4f}\n")
        fh.write(f"  EER: {res['eer']*100:.2f}%\n")
        fh.write(f"  min-tDCF: {res['tdcf']:.4f}\n")
        fh.write("  confusion matrix (rows=true, cols=pred, order=[bonafide, spoof]):\n")
        for row in res["cm"]:
            fh.write("    " + " ".join(f"{v:6d}" for v in row) + "\n")
    fh.write("-" * 50 + "\n")
    fh.flush()


FREQ_RANGES = [4000, 6000, 8000]
SCALES = ["mel", "myscale"]
SCENARIOS = [(scale, freq_max) for scale in SCALES for freq_max in FREQ_RANGES]


def run_all_scenarios(log_path="asvspoof_svm_lr_freqrange_results.txt", n_filters=40, fs=16000):
    """Runs mel / myscale x {0-4kHz, 0-6kHz, 0-8kHz} scenarios (6 total),
    each with linear SVM + logistic regression, fit on ASVspoof2019 LA
    train and reported on eval (EER, min-tDCF, bonafide/spoof confusion
    matrix)."""
    with open(log_path, "w") as fh:
        fh.write("ASVspoof2019 LA — filterbank comparison: linear SVM vs. logistic regression\n")
        fh.write(f"n_filters={n_filters}, fs={fs}, freq_ranges={FREQ_RANGES}\n")
        fh.write("=" * 50 + "\n")

    for scale, freq_max in SCENARIOS:
        result = run_experiment(scale=scale, freq_max=freq_max, n_filters=n_filters, fs=fs)

        with open(log_path, "a") as fh:
            _write_result(fh, result)

        del result
        gc.collect()

    print(f"\nAll scenarios complete. Results written to {log_path}")


if __name__ == "__main__":
    run_all_scenarios()