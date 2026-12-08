import os
import gc
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")  # non-interactive: never opens a blocking window
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_curve, recall_score, auc
from sklearn.utils.class_weight import compute_class_weight
from scipy.stats import norm
from multiprocessing import Pool, cpu_count
from tqdm import tqdm


# --------------------------------------------------------------- ASVspoof2019 LA config
# Edit these to your local layout. Labels come from the protocol text files,
# not from folder structure.
ASVSPOOF_BASE = "/home/uthpala/Uthpala/Workspace/Datasets/LA"

ASVSPOOF_TRAIN_AUDIO_DIR = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_train", "flac")
ASVSPOOF_DEV_AUDIO_DIR   = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_dev", "flac")
ASVSPOOF_EVAL_AUDIO_DIR  = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_eval", "flac")

ASVSPOOF_PROTOCOL_DIR = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_cm_protocols")
ASVSPOOF_TRAIN_PROTOCOL = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.train.trn.txt")
ASVSPOOF_DEV_PROTOCOL   = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.dev.trl.txt")
ASVSPOOF_EVAL_PROTOCOL  = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.eval.trl.txt")

ASVSPOOF_AUDIO_EXT = ".flac"

# Use half of each split (stratified by bonafide/spoof so the class ratio
# is preserved) — set to 1.0 to use the full dataset.
DATASET_FRACTION = 1

_SPLIT_AUDIO_DIRS = {
    "train": ASVSPOOF_TRAIN_AUDIO_DIR,
    "dev": ASVSPOOF_DEV_AUDIO_DIR,
    "eval": ASVSPOOF_EVAL_AUDIO_DIR,
}
_SPLIT_PROTOCOLS = {
    "train": ASVSPOOF_TRAIN_PROTOCOL,
    "dev": ASVSPOOF_DEV_PROTOCOL,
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


def mel_edges(n_filters, fs, f_min=20.0):
    """n_filters+2 boundary/center frequencies equally spaced on the mel scale."""
    f_max = fs / 2.0
    m_min, m_max = hz_to_mel(f_min), hz_to_mel(f_max)
    m_marks = np.linspace(m_min, m_max, n_filters + 2)
    return mel_to_hz(m_marks)


# ------------------------------------------------------------ "my" scale
def hill(p, x):
    x = np.asarray(x, dtype=np.float32)
    return p[0] + (p[1] - p[0]) / (1 + (p[2] / np.maximum(x, np.finfo(np.float32).eps)) ** p[3])


def myscale_edges(n_filters, fs):
    """n_filters+2 boundary/center frequencies via the Hill-function warping.

    Matches the finalized MATLAB version:
        p = [20, fs, 1, 2];
        edges = min(hillFn(p, linspace(0, 1, nFilt+2)), fs/2);
        edges(1) = 0;
    """
    p = [20, fs, 1, 2]
    u_marks = np.linspace(0, 1, n_filters + 2)
    edges = np.minimum(hill(p, u_marks), fs / 2.0)
    edges[0] = 0.0
    return edges


# --------------------------------------------------------------- ERB scale (triangular filters)
def erb_rate(f):
    """Glasberg & Moore (1990) ERB-rate (cams) at frequency f (Hz)."""
    return 21.4 * np.log10(4.37 * f / 1000.0 + 1.0)


def erb_rate_inv(e):
    return (10 ** (e / 21.4) - 1.0) * 1000.0 / 4.37


def erb_edges(n_filters, fs, f_min=20.0):
    """n_filters+2 boundary/center frequencies equally spaced on the
    ERB-rate scale (still fed into the same triangular filterbank as mel
    and myscale — this is ERB spacing, not a roex filter shape)."""
    f_max = fs / 2.0
    e_min, e_max = erb_rate(f_min), erb_rate(f_max)
    e_marks = np.linspace(e_min, e_max, n_filters + 2)
    return erb_rate_inv(e_marks)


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
def build_filterbank(fs, n_freq_bins, n_filters=40, scale="mel"):
    """scale: 'mel', 'myscale' (Hill-function spaced), or 'erb'
    (ERB-rate spaced) — all built as triangular filters."""
    if scale == "mel":
        return triangular_filterbank(mel_edges(n_filters, fs), n_freq_bins, fs)
    elif scale == "myscale":
        return triangular_filterbank(myscale_edges(n_filters, fs), n_freq_bins, fs)
    elif scale == "erb":
        return triangular_filterbank(erb_edges(n_filters, fs), n_freq_bins, fs)
    else:
        raise ValueError(f"Unknown scale '{scale}'")


# ----------------------------------------------------------- STFT features (raw — no filterbank here)
def _stft_raw_worker(args):
    f, fs, n_fft, hop_length = args
    x = load_and_normalize(f, fs)
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length, window="hamming")).astype(np.float32, copy=False)
    return S


def get_stft_raw_matrices_from_paths(paths, fs, n_fft, hop_length, n_workers=None):
    """Raw (unfiltered) STFT magnitude matrices — computed once per split and
    reused across every scale, so audio is only ever loaded/STFT'd once."""
    n_workers = n_workers or min(4, max(1, cpu_count() - 1))
    args = [(p, fs, n_fft, hop_length) for p in paths]
    with Pool(n_workers) as pool:
        matrices = list(tqdm(pool.imap(_stft_raw_worker, args, chunksize=32),
                              total=len(paths), desc="STFT (raw)"))
    gc.collect()
    return matrices


def filter_and_db(raw_mats, filterbank):
    """Apply a filterbank to already-computed raw STFT matrices and convert
    to dB — the cheap, scale-specific step that runs once per scale."""
    db_specs = []
    for S in raw_mats:
        filtered = filterbank @ S
        db = 20 * np.log10(np.abs(filtered) + np.finfo(np.float32).eps).astype(np.float32, copy=False)
        db_specs.append(db)
    return db_specs


# ---------------------------------------------------------------- EER
def compute_eer(labels, scores):
    """labels: 0/1 array (1 = spoof/positive class); scores: higher => more 'spoof'."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


# ---------------------------------------------------------------- ROC / DET curve plots
_DET_TICKS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 40, 60, 80, 90, 95, 98, 99, 99.5, 99.8, 99.9]


def _apply_det_axis(ax):
    """Probit-scale ticks/limits for a classic DET-curve look."""
    tick_locs = norm.ppf(np.array(_DET_TICKS) / 100.0)
    ax.set_xticks(tick_locs)
    ax.set_xticklabels([str(t) for t in _DET_TICKS], rotation=90)
    ax.set_yticks(tick_locs)
    ax.set_yticklabels([str(t) for t in _DET_TICKS])
    lim = norm.ppf(0.001), norm.ppf(0.999)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.grid(True, linestyle=':')


def plot_roc_curve(labels, scores, title, save_path):
    """labels: 0/1 array (1 = spoof/positive class); scores: higher => more 'spoof'."""
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(title)
    ax.legend(loc='lower right')
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def plot_det_curve(labels, scores, title, save_path):
    """labels: 0/1 array (1 = spoof/positive class); scores: higher => more 'spoof'.
    (Named separately from compute_det_curve below, which sweeps Pmiss/Pfa
    for min-tDCF rather than producing a plot.)"""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    eps = 1e-6
    pfa = np.clip(fpr, eps, 1 - eps)
    pmiss = np.clip(fnr, eps, 1 - eps)
    fig, ax = plt.subplots()
    ax.plot(norm.ppf(pfa), norm.ppf(pmiss))
    _apply_det_axis(ax)
    ax.set_xlabel('False Alarm probability (%)')
    ax.set_ylabel('Miss probability (%)')
    ax.set_title(title)
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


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


# ---------------------------------------------------------------- model
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 2)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.gap(x).flatten(1)
        return self.fc(x)


class SpecDataset(Dataset):
    def __init__(self, specs, labels, target_hw=(128, 128)):
        self.labels = labels
        self.target_hw = target_hw
        self.data = []
        for s in specs:
            s = np.abs(s).astype(np.float32)
            s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
            s = (s - s.mean()) / (s.std() + 1e-8)
            t = torch.from_numpy(s).unsqueeze(0).unsqueeze(0)
            t = torch.nn.functional.interpolate(t, size=target_hw, mode='bilinear', align_corners=False)
            self.data.append(t.squeeze(0))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


# --------------------------------------------------------------- train / dev-select / eval
def train_and_evaluate(train_ds, dev_ds, eval_ds,
                        epochs=200, batch_size=32, lr=1e-3, print_every=20, patience=15,
                        num_workers=4, title="CNN", cm_save_path=None,
                        roc_save_path=None, det_save_path=None, random_state=42):
    """random_state seeds the model init and the train loader's shuffling —
    train/dev/eval membership itself is fixed by the ASVspoof protocol, so
    repeated calls with different random_state values still give
    independent training runs on the same splits."""
    print(f"\n===== {title} (seed={random_state}) =====")
    torch.manual_seed(random_state)

    n_train = len(train_ds)

    g = torch.Generator()
    g.manual_seed(random_state)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True, generator=g)
    dev_loader = DataLoader(dev_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_labels_arr = np.asarray(train_ds.labels)
    classes = np.array([0, 1])
    class_weights_arr = compute_class_weight(class_weight='balanced', classes=classes, y=train_labels_arr)
    class_weights = torch.tensor(class_weights_arr, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    best_dev_uar = -1.0
    best_state = None
    epochs_no_improve = 0
    epoch_log = []

    for epoch in tqdm(range(epochs), desc="Training", miniters=20, mininterval=0):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        # Model selection uses dev UAR (macro recall), not raw accuracy —
        # with ~90% spoof in this dataset, raw accuracy rewards a model
        # that just always predicts spoof. UAR treats both classes equally
        # regardless of how imbalanced they are.
        model.eval()
        dev_preds, dev_labels_list = [], []
        with torch.no_grad():
            for x, y in dev_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                preds = model(x).argmax(dim=1)
                dev_preds.extend(preds.cpu().numpy())
                dev_labels_list.extend(y.cpu().numpy())
        dev_uar = recall_score(dev_labels_list, dev_preds, average='macro', zero_division=0)
        dev_acc = accuracy_score(dev_labels_list, dev_preds)

        if (epoch + 1) % print_every == 0 or epoch == epochs - 1:
            line = (f"Epoch {epoch+1}/{epochs}  train_loss={total_loss/n_train:.4f}  "
                    f"dev_acc={dev_acc:.4f}  dev_UAR={dev_uar:.4f}")
            tqdm.write(line)
            epoch_log.append(line)

        if dev_uar > best_dev_uar:
            best_dev_uar = dev_uar
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                line = f"Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)"
                tqdm.write(line)
                epoch_log.append(line)
                break

    model.load_state_dict(best_state)

    # Final metrics are reported on eval only — train/dev never touch EER/tDCF.
    model.eval()
    all_preds, all_labels, all_scores = [], [], []
    with torch.no_grad():
        for x, y in eval_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1]  # P(spoof)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_scores.extend(probs.cpu().numpy())

    final_acc = accuracy_score(all_labels, all_preds)
    eer = compute_eer(all_labels, all_scores)

    all_labels_arr = np.array(all_labels)
    all_scores_arr = np.array(all_scores)
    cm_bonafide_dir = 1.0 - all_scores_arr  # higher => more bonafide-like
    bona_scores = cm_bonafide_dir[all_labels_arr == 0]
    spoof_scores = cm_bonafide_dir[all_labels_arr == 1]
    min_tdcf = compute_min_tdcf(bona_scores, spoof_scores)

    print(f"\nFinal {title} (seed={random_state}) EVAL: accuracy={final_acc:.4f}  "
          f"EER={eer*100:.2f}%  min-tDCF={min_tdcf:.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['bonafide', 'spoof'])
    fig, ax = plt.subplots()
    disp.plot(cmap='Blues', ax=ax)
    ax.set_title(f'{title} Confusion Matrix (eval, seed={random_state})')
    if cm_save_path:
        fig.savefig(cm_save_path, bbox_inches='tight')
    plt.close(fig)

    if roc_save_path:
        plot_roc_curve(all_labels, all_scores, f'{title} ROC (eval, seed={random_state})', roc_save_path)
    if det_save_path:
        plot_det_curve(all_labels, all_scores, f'{title} DET (eval, seed={random_state})', det_save_path)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_acc, eer, min_tdcf, cm, epoch_log


# --------------------------------------------------------------- repeated runs per scale
def run_scenario_repeated(scale, raw_train, train_labels, raw_dev, dev_labels, raw_eval, eval_labels,
                           n_filters=40, fs=16000, n_runs=5, base_seed=42, cm_save_dir="."):
    """Builds the filterbank for this scale once and applies it to the
    already-computed raw STFT matrices for each split, then trains/evaluates
    n_runs independent CNN runs (different init + shuffle per run; the
    protocol-defined train/dev/eval membership never changes) and reports
    per-run accuracy/EER/min-tDCF/confusion matrix plus mean +/- std."""
    n_freq_bins = raw_train[0].shape[0]
    filterbank = build_filterbank(fs, n_freq_bins, n_filters=n_filters, scale=scale)

    train_ds = SpecDataset(filter_and_db(raw_train, filterbank), train_labels)
    dev_ds = SpecDataset(filter_and_db(raw_dev, filterbank), dev_labels)
    eval_ds = SpecDataset(filter_and_db(raw_eval, filterbank), eval_labels)

    tag = f"{scale} (dB)"
    runs = []
    for i in range(n_runs):
        seed = base_seed + i
        acc, eer, tdcf, cm, log = train_and_evaluate(
            train_ds, dev_ds, eval_ds, title=tag, random_state=seed,
            cm_save_path=os.path.join(cm_save_dir, f"cm_{scale}_run{i+1}.png"),
            roc_save_path=os.path.join(cm_save_dir, f"roc_{scale}_run{i+1}.png"),
            det_save_path=os.path.join(cm_save_dir, f"det_{scale}_run{i+1}.png"))
        runs.append({"seed": seed, "acc": acc, "eer": eer, "tdcf": tdcf, "cm": cm, "log": log})

    del train_ds, dev_ds, eval_ds
    gc.collect()

    accs = np.array([r["acc"] for r in runs])
    eers = np.array([r["eer"] for r in runs])
    tdcfs = np.array([r["tdcf"] for r in runs])

    return {
        "scale": scale,
        "runs": runs,
        "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
        "eer_mean": float(eers.mean()), "eer_std": float(eers.std()),
        "tdcf_mean": float(tdcfs.mean()), "tdcf_std": float(tdcfs.std()),
    }


def _write_result(fh, result):
    fh.write(f"\n[{result['scale']}]\n")
    for i, r in enumerate(result["runs"]):
        fh.write(f"\n  -- run {i+1} (seed={r['seed']}) --\n")
        for line in r["log"]:
            fh.write(f"  {line}\n")
        fh.write(f"  accuracy: {r['acc']:.4f}\n")
        fh.write(f"  EER: {r['eer']*100:.2f}%\n")
        fh.write(f"  min-tDCF: {r['tdcf']:.4f}\n")
        fh.write("  confusion matrix (rows=true, cols=pred, order=[bonafide, spoof]):\n")
        for row in r["cm"]:
            fh.write("    " + " ".join(f"{v:6d}" for v in row) + "\n")
    fh.write(f"\n  -- summary across {len(result['runs'])} runs --\n")
    fh.write(f"  accuracy: {result['acc_mean']:.4f} +/- {result['acc_std']:.4f}\n")
    fh.write(f"  EER: {result['eer_mean']*100:.2f}% +/- {result['eer_std']*100:.2f}%\n")
    fh.write(f"  min-tDCF: {result['tdcf_mean']:.4f} +/- {result['tdcf_std']:.4f}\n")
    fh.write("-" * 50 + "\n")
    fh.flush()


SCALES = ["mel", "myscale", "erb"]
N_RUNS = 2


def run_all_scenarios(log_path="asvspoof_cnn_2runs_results.txt", n_filters=40, fs=16000, n_runs=N_RUNS):
    """Raw STFT is computed exactly once per split (train, dev, eval) up
    front and reused for both scales — the filterbank differs, the raw
    STFT does not. Each scale is then trained n_runs times (default 5)
    with a different seed per run, reporting per-run accuracy/EER/min-tDCF/
    confusion matrix plus mean +/- std across runs."""
    n_fft = round(0.025 * fs)
    hop_length = n_fft // 2

    train_files, train_labels = load_asvspoof_protocol(_SPLIT_PROTOCOLS["train"], fraction=DATASET_FRACTION)
    dev_files, dev_labels = load_asvspoof_protocol(_SPLIT_PROTOCOLS["dev"], fraction=DATASET_FRACTION)
    eval_files, eval_labels = load_asvspoof_protocol(_SPLIT_PROTOCOLS["eval"], fraction=DATASET_FRACTION)

    train_paths = [os.path.join(_SPLIT_AUDIO_DIRS["train"], f + ASVSPOOF_AUDIO_EXT) for f in train_files]
    dev_paths = [os.path.join(_SPLIT_AUDIO_DIRS["dev"], f + ASVSPOOF_AUDIO_EXT) for f in dev_files]
    eval_paths = [os.path.join(_SPLIT_AUDIO_DIRS["eval"], f + ASVSPOOF_AUDIO_EXT) for f in eval_files]

    raw_train = get_stft_raw_matrices_from_paths(train_paths, fs, n_fft, hop_length)
    raw_dev = get_stft_raw_matrices_from_paths(dev_paths, fs, n_fft, hop_length)
    raw_eval = get_stft_raw_matrices_from_paths(eval_paths, fs, n_fft, hop_length)

    with open(log_path, "w") as fh:
        fh.write(f"ASVspoof2019 LA — filterbank comparison — {n_runs} runs per scale\n")
        fh.write(f"n_filters={n_filters}, fs={fs}\n")
        fh.write("=" * 50 + "\n")

    for scale in SCALES:
        result = run_scenario_repeated(scale, raw_train, train_labels, raw_dev, dev_labels,
                                        raw_eval, eval_labels, n_filters=n_filters, fs=fs, n_runs=n_runs)

        with open(log_path, "a") as fh:
            _write_result(fh, result)

        del result
        gc.collect()

    print(f"\nAll scenarios complete. Results written to {log_path}")


if __name__ == "__main__":
    run_all_scenarios()