import os
import gc
import glob
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")  # non-interactive: never opens a blocking window
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_curve, auc
from scipy.stats import norm
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

AUDIO_DIR_REAL = "/home/uthpala/Uthpala/Workspace/Datasets/release_in_the_wild/real"
AUDIO_DIR_FAKE = "/home/uthpala/Uthpala/Workspace/Datasets/release_in_the_wild/fake"

# AUDIO_DIR_REAL = "/home/uthpala/Uthpala/Workspace/Datasets/testing/real"
# AUDIO_DIR_FAKE = "/home/uthpala/Uthpala/Workspace/Datasets/testing/fake"

# AUDIO_DIR_REAL = r"D:\Resubmission-FBC\Random_work\May-1\AASP_Deepfake_Bessel\Datasets\ITW_test2\real"
# AUDIO_DIR_FAKE = r"D:\Resubmission-FBC\Random_work\May-1\AASP_Deepfake_Bessel\Datasets\ITW_test2\fake"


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


def build_filterbank(fs, n_freq_bins, n_filters=40, scale="mel"):
    """scale: 'mel', 'myscale' (Hill-function spaced), or 'erb'
    (ERB-rate spaced) — all built as triangular filters."""
    if scale == "mel":
        edges = mel_edges(n_filters, fs)
    elif scale == "myscale":
        edges = myscale_edges(n_filters, fs)
    elif scale == "erb":
        edges = erb_edges(n_filters, fs)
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
    """labels: 0/1 array (1 = fake/positive class); scores: higher => more 'fake'."""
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
    """labels: 0/1 array (1 = fake/positive class); scores: higher => more 'fake'."""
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


def train_and_evaluate(specs, labels_int, epochs=200, batch_size=32, lr=1e-3, print_every=20,
                        patience=15, num_workers=4, title="CNN", cm_save_path=None,
                        roc_save_path=None, det_save_path=None, random_state=42):
    """random_state seeds both the train/val split and the model init/shuffle,
    so repeated calls with different random_state values give independent runs."""
    print(f"\n===== {title} (seed={random_state}) =====")
    torch.manual_seed(random_state)

    dataset = SpecDataset(specs, labels_int)

    idx_train, idx_val = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        stratify=labels_int,
        random_state=random_state,
    )
    train_ds, val_ds = Subset(dataset, idx_train), Subset(dataset, idx_val)
    n_train = len(train_ds)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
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

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        val_acc = correct / total if total > 0 else np.float32('nan')

        if (epoch + 1) % print_every == 0 or epoch == epochs - 1:
            line = f"Epoch {epoch+1}/{epochs}  train_loss={total_loss/n_train:.4f}  val_acc={val_acc:.4f}"
            tqdm.write(line)
            epoch_log.append(line)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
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

    model.eval()
    all_preds, all_labels, all_scores = [], [], []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1]  # P(fake)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_scores.extend(probs.cpu().numpy())

    final_acc = accuracy_score(all_labels, all_preds)
    eer = compute_eer(all_labels, all_scores)
    print(f"\nFinal {title} (seed={random_state}) val accuracy: {final_acc:.4f}  EER: {eer*100:.2f}%")

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['real', 'fake'])
    fig, ax = plt.subplots()
    disp.plot(cmap='Blues', ax=ax)
    ax.set_title(f'{title} Confusion Matrix (seed={random_state})')
    if cm_save_path:
        fig.savefig(cm_save_path, bbox_inches='tight')
    plt.close(fig)

    if roc_save_path:
        plot_roc_curve(all_labels, all_scores, f'{title} ROC (seed={random_state})', roc_save_path)
    if det_save_path:
        plot_det_curve(all_labels, all_scores, f'{title} DET (seed={random_state})', det_save_path)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_acc, eer, cm, epoch_log


# --------------------------------------------------------------- repeated runs per scale
def run_scenario_repeated(scale, all_mats, labels_int, n_filters=40, fs=16000, n_runs=2,
                           base_seed=42, cm_save_dir="."):
    """Builds the filterbank for this scale once, filters the (already
    computed) raw STFT matrices once, then trains/evaluates n_runs
    independent CNN runs (different train/val split + init per run) and
    reports per-run accuracy/EER/confusion matrix plus the mean +/- std
    across runs."""
    n_freq_bins = all_mats[0].shape[0]
    filterbank = build_filterbank(fs, n_freq_bins, n_filters=n_filters, scale=scale)
    filtered_specs = [filterbank @ mat for mat in all_mats]
    db_specs = [20 * np.log10(np.abs(s) + np.finfo(np.float32).eps) for s in filtered_specs]
    del filtered_specs
    gc.collect()

    tag = f"tri-{scale} / STFT (dB)"
    runs = []
    for i in range(n_runs):
        seed = base_seed + i
        acc, eer, cm, log = train_and_evaluate(
            db_specs, labels_int, title=tag, random_state=seed,
            cm_save_path=os.path.join(cm_save_dir, f"cm_{scale}_run{i+1}.png"),
            roc_save_path=os.path.join(cm_save_dir, f"roc_{scale}_run{i+1}.png"),
            det_save_path=os.path.join(cm_save_dir, f"det_{scale}_run{i+1}.png"))
        runs.append({"seed": seed, "acc": acc, "eer": eer, "cm": cm, "log": log})

    del db_specs
    gc.collect()

    accs = np.array([r["acc"] for r in runs])
    eers = np.array([r["eer"] for r in runs])

    return {
        "scale": scale,
        "runs": runs,
        "acc_mean": float(accs.mean()), "acc_std": float(accs.std()),
        "eer_mean": float(eers.mean()), "eer_std": float(eers.std()),
    }


def _write_result(fh, result):
    fh.write(f"\n[{result['scale']}]\n")
    for i, r in enumerate(result["runs"]):
        fh.write(f"\n  -- run {i+1} (seed={r['seed']}) --\n")
        for line in r["log"]:
            fh.write(f"  {line}\n")
        fh.write(f"  accuracy: {r['acc']:.4f}\n")
        fh.write(f"  EER: {r['eer']*100:.2f}%\n")
        fh.write("  confusion matrix (rows=true, cols=pred, order=[real, fake]):\n")
        for row in r["cm"]:
            fh.write("    " + " ".join(f"{v:6d}" for v in row) + "\n")
    fh.write(f"\n  -- summary across {len(result['runs'])} runs --\n")
    fh.write(f"  accuracy: {result['acc_mean']:.4f} +/- {result['acc_std']:.4f}\n")
    fh.write(f"  EER: {result['eer_mean']*100:.2f}% +/- {result['eer_std']*100:.2f}%\n")
    fh.write("-" * 50 + "\n")
    fh.flush()


SCALES = ["mel", "myscale", "erb"]
N_RUNS = 5


def run_all_scenarios(log_path="tri_results_5runs.txt", n_filters=40, fs=16000, n_runs=N_RUNS):
    """STFT is computed exactly once (for real and once for fake) up front
    and reused for both scales — the filterbank differs, the raw STFT does
    not. Each scale is then trained n_runs times (default 5) with a
    different seed per run, reporting per-run accuracy/EER/confusion
    matrix plus mean +/- std across runs."""
    all_mats_real, _ = get_stft_matrices(AUDIO_DIR_REAL, fs)
    all_mats_fake, _ = get_stft_matrices(AUDIO_DIR_FAKE, fs)
    labels_int = [0] * len(all_mats_real) + [1] * len(all_mats_fake)
    all_mats = all_mats_real + all_mats_fake
    del all_mats_real, all_mats_fake
    gc.collect()

    with open(log_path, "w") as fh:
        fh.write(f"triangular filterbank comparison — {n_runs} runs per scale\n")
        fh.write(f"n_filters={n_filters}, fs={fs}\n")
        fh.write("=" * 50 + "\n")

    for scale in SCALES:
        result = run_scenario_repeated(scale, all_mats, labels_int, n_filters=n_filters, fs=fs, n_runs=n_runs)

        with open(log_path, "a") as fh:
            _write_result(fh, result)

        del result
        gc.collect()

    print(f"\nAll scenarios complete. Results written to {log_path}")


if __name__ == "__main__":
    run_all_scenarios()