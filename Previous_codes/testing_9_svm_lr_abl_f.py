import os
import gc
import glob
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")  # non-interactive: never opens a blocking window
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from multiprocessing import Pool, cpu_count
from tqdm import tqdm


AUDIO_DIR_REAL = r"D:\Resubmission-FBC\Random_work\May-1\AASP_Deepfake_Bessel\Datasets\ITW_original\real"
AUDIO_DIR_FAKE = r"D:\Resubmission-FBC\Random_work\May-1\AASP_Deepfake_Bessel\Datasets\ITW_original\fake"


def load_and_normalize(path, fs):
    x, _ = librosa.load(path, sr=fs, mono=True)
    x = x - np.mean(x)
    x = x / np.max(np.abs(x))
    return x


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


def build_filterbank(fs, n_freq_bins, n_filters=40, scale="mel", f_max=None):
    """scale: 'mel' (standard mel-spaced triangular filters) or
    'myscale' (Hill-function spaced triangular filters).
    f_max: restrict filter coverage to [0, f_max] Hz (defaults to Nyquist)."""
    if scale == "mel":
        edges = mel_edges(n_filters, fs, f_max=f_max)
    elif scale == "myscale":
        edges = myscale_edges(n_filters, fs, f_max=f_max)
    else:
        raise ValueError(f"Unknown scale '{scale}'")
    return triangular_filterbank(edges, n_freq_bins, fs)


# ----------------------------------------------------------- STFT features
def _stft_worker(args):
    f, fs, n_fft, hop_length = args
    x = load_and_normalize(f, fs)
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length, window="hamming"))
    return S


def get_stft_matrices(audio_dir, fs, n_fft=None, hop_length=None, n_workers=None):
    n_fft = n_fft or round(0.025 * fs)   # 25 ms window
    hop_length = hop_length or n_fft // 2
    files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    n_workers = n_workers or max(1, cpu_count() - 1)
    args = [(f, fs, n_fft, hop_length) for f in files]
    with Pool(n_workers) as pool:
        matrices = list(tqdm(pool.imap(_stft_worker, args, chunksize=32),
                              total=len(files), desc=f"STFT ({os.path.basename(audio_dir)})"))
    return matrices, files


def plot_spectrogram(mat, title):
    plt.figure()
    plt.imshow(np.abs(mat), aspect='auto', origin='lower', cmap='magma')
    plt.colorbar(label='Amplitude')
    plt.xlabel('Frame')
    plt.ylabel('Filter index')
    plt.title(title)


# ---------------------------------------------------------------- EER
def compute_eer(labels, scores):
    """labels: 0/1 array (1 = fake/positive class); scores: higher => more 'fake'."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


# ------------------------------------------------------- fixed-length pooling
def spec_to_feature_vector(spec, n_freq_bins):
    """Collapse a (n_filters, n_frames) spectrogram into a fixed-length
    feature vector via per-filter mean + std over time (frame-count-invariant,
    unlike flattening)."""
    s = np.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)
    mean = s.mean(axis=1)
    std = s.std(axis=1)
    return np.concatenate([mean, std]).astype(np.float32)


# ---------------------------------------------------------------- classifiers
def train_and_evaluate(specs, labels_int, title="clf", cm_save_dir="."):
    """Trains LinearSVC and LogisticRegression on pooled feature vectors,
    reports accuracy + EER + confusion matrix for each."""
    print(f"\n===== {title} =====")

    X = np.stack([spec_to_feature_vector(s, specs[0].shape[0]) for s in specs])
    y = np.array(labels_int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    results = {}

    # --- Linear SVM (calibrated for probability scores -> EER) ---
    base_svm = LinearSVC(class_weight="balanced", random_state=42, max_iter=10000)
    svm = CalibratedClassifierCV(base_svm, cv=3)
    svm.fit(X_train, y_train)
    svm_preds = svm.predict(X_val)
    svm_scores = svm.predict_proba(X_val)[:, 1]  # P(fake)
    svm_acc = accuracy_score(y_val, svm_preds)
    svm_eer = compute_eer(y_val, svm_scores)
    svm_cm = confusion_matrix(y_val, svm_preds)
    print(f"Linear SVM  -> acc: {svm_acc:.4f}  EER: {svm_eer*100:.2f}%")
    results["svm"] = {"acc": svm_acc, "eer": svm_eer, "cm": svm_cm}

    # --- Logistic Regression ---
    lr = LogisticRegression(class_weight="balanced", max_iter=10000, random_state=42)
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_val)
    lr_scores = lr.predict_proba(X_val)[:, 1]
    lr_acc = accuracy_score(y_val, lr_preds)
    lr_eer = compute_eer(y_val, lr_scores)
    lr_cm = confusion_matrix(y_val, lr_preds)
    print(f"LogReg      -> acc: {lr_acc:.4f}  EER: {lr_eer*100:.2f}%")
    results["logreg"] = {"acc": lr_acc, "eer": lr_eer, "cm": lr_cm}

    for name, res in results.items():
        disp = ConfusionMatrixDisplay(confusion_matrix=res["cm"], display_labels=['real', 'fake'])
        fig, ax = plt.subplots()
        disp.plot(cmap='Blues', ax=ax)
        ax.set_title(f'{title} — {name} Confusion Matrix')
        fig.savefig(os.path.join(cm_save_dir, f"cm_{title.replace(' ', '_').replace('/', '-')}_{name}.png"),
                    bbox_inches='tight')
        plt.close(fig)

    return results


# --------------------------------------------------------------- experiment
def run_experiment(scale, freq_max, n_filters=40, fs=16000):
    """scale: 'mel' or 'myscale'. freq_max: restrict filterbank coverage to
    [0, freq_max] Hz. STFT features only (FBC pipeline removed).

    Returns a dict of SVM/LogReg results (accuracy, EER, confusion matrix)
    for this (scale, freq_max) combination. Feature matrices are freed
    before returning.
    """
    mats_real, _ = get_stft_matrices(AUDIO_DIR_REAL, fs)
    mats_fake, _ = get_stft_matrices(AUDIO_DIR_FAKE, fs)

    labels_str = ['real'] * len(mats_real) + ['fake'] * len(mats_fake)
    all_mats = mats_real + mats_fake
    labels_int = [0 if l == 'real' else 1 for l in labels_str]
    del mats_real, mats_fake, labels_str
    gc.collect()

    n_freq_bins = all_mats[0].shape[0]
    filterbank = build_filterbank(fs, n_freq_bins, n_filters=n_filters, scale=scale, f_max=freq_max)

    filtered_specs = [filterbank @ mat for mat in all_mats]
    del all_mats
    gc.collect()

    tag = f"tri-{scale} / STFT / 0-{freq_max // 1000}kHz"

    db_specs = [20 * np.log10(np.abs(s) + np.finfo(np.float32).eps) for s in filtered_specs]
    del filtered_specs
    gc.collect()

    clf_results = train_and_evaluate(db_specs, labels_int, title=f"{tag} (dB)")
    del db_specs, labels_int
    gc.collect()

    return {"scale": scale, "freq_max": freq_max, "clf_results": clf_results}


def _write_result(fh, result):
    tag = f"[{result['scale']} / 0-{result['freq_max'] // 1000}kHz]"
    fh.write(f"\n{tag}\n")
    for clf_name, res in result["clf_results"].items():
        fh.write(f"\n  -- {clf_name} --\n")
        fh.write(f"  final accuracy: {res['acc']:.4f}\n")
        fh.write(f"  EER: {res['eer']*100:.2f}%\n")
        fh.write("  confusion matrix (rows=true, cols=pred, order=[real, fake]):\n")
        for row in res["cm"]:
            fh.write("    " + " ".join(f"{v:6d}" for v in row) + "\n")
    fh.write("-" * 50 + "\n")
    fh.flush()


FREQ_RANGES = [4000, 6000, 8000]
SCALES = ["mel", "myscale"]
SCENARIOS = [(scale, freq_max) for scale in SCALES for freq_max in FREQ_RANGES]


def run_all_scenarios(log_path="tri_results_svm_lr_freqrange.txt", n_filters=40, fs=16000):
    """Runs mel vs. myscale x {0-4kHz, 0-6kHz, 0-8kHz} scenarios (6 total),
    each with linear SVM + logistic regression evaluated on STFT-derived dB
    filterbank energies. Results are appended to log_path per scenario;
    nothing from a finished scenario is kept around."""
    with open(log_path, "w") as fh:
        fh.write("triangular filterbank comparison: linear SVM vs. logistic regression\n")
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