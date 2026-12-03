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
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, roc_curve, recall_score
from sklearn.utils.class_weight import compute_class_weight
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# ================================================================= config
AUDIO_DIR_REAL = "/home/uthpala/Uthpala/Workspace/Datasets/release_in_the_wild/real"
AUDIO_DIR_FAKE = "/home/uthpala/Uthpala/Workspace/Datasets/release_in_the_wild/fake"

ASVSPOOF_BASE = "/home/uthpala/Uthpala/Workspace/Datasets/LA"
ASVSPOOF_TRAIN_AUDIO_DIR = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_train", "flac")
ASVSPOOF_DEV_AUDIO_DIR   = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_dev", "flac")
ASVSPOOF_EVAL_AUDIO_DIR  = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_eval", "flac")
ASVSPOOF_PROTOCOL_DIR = os.path.join(ASVSPOOF_BASE, "ASVspoof2019_LA_cm_protocols")
ASVSPOOF_TRAIN_PROTOCOL = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.train.trn.txt")
ASVSPOOF_DEV_PROTOCOL   = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.dev.trl.txt")
ASVSPOOF_EVAL_PROTOCOL  = os.path.join(ASVSPOOF_PROTOCOL_DIR, "ASVspoof2019.LA.cm.eval.trl.txt")
ASVSPOOF_AUDIO_EXT = ".flac"
DATASET_FRACTION = 1

_SPLIT_AUDIO_DIRS = {"train": ASVSPOOF_TRAIN_AUDIO_DIR, "dev": ASVSPOOF_DEV_AUDIO_DIR, "eval": ASVSPOOF_EVAL_AUDIO_DIR}
_SPLIT_PROTOCOLS = {"train": ASVSPOOF_TRAIN_PROTOCOL, "dev": ASVSPOOF_DEV_PROTOCOL, "eval": ASVSPOOF_EVAL_PROTOCOL}

# ASV error rates for the ASV system paired with the CM — required for
# min-tDCF, NOT a property of the CM itself. Verify against the official
# ASVspoof2019 tDCF toolkit before reporting min-tDCF numbers.
ASV_PFA = 0.0344
ASV_PMISS = 0.0148
ASV_PMISS_SPOOF = 0.0

SCALE = "erb"
FREQ_RANGES = [4000, 6000, 8000]


def load_and_normalize(path, fs):
    x, _ = librosa.load(path, sr=fs, mono=True)
    x = x - np.mean(x)
    x = x / np.max(np.abs(x))
    return x


# --------------------------------------------------------------- ERB scale (triangular filters)
def erb_rate(f):
    """Glasberg & Moore (1990) ERB-rate (cams) at frequency f (Hz)."""
    return 21.4 * np.log10(4.37 * f / 1000.0 + 1.0)


def erb_rate_inv(e):
    return (10 ** (e / 21.4) - 1.0) * 1000.0 / 4.37


def erb_edges(n_filters, fs, f_min=20.0, f_max=None):
    """n_filters+2 boundary/center frequencies equally spaced on the
    ERB-rate scale, restricted to [f_min, f_max] (f_max defaults to
    Nyquist)."""
    f_max = f_max if f_max is not None else fs / 2.0
    e_min, e_max = erb_rate(f_min), erb_rate(f_max)
    e_marks = np.linspace(e_min, e_max, n_filters + 2)
    return erb_rate_inv(e_marks)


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


def build_filterbank(fs, n_freq_bins, n_filters=40, f_max=None):
    """ERB-rate spaced triangular filterbank. f_max restricts coverage to
    [0, f_max] Hz (defaults to Nyquist)."""
    edges = erb_edges(n_filters, fs, f_max=f_max)
    return triangular_filterbank(edges, n_freq_bins, fs)


# ---------------------------------------------------------------- EER
def compute_eer(labels, scores):
    """labels: 0/1 array (1 = positive class); scores: higher => more 'positive'."""
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2.0)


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


# ================================================================= ITW (In-the-Wild)
def _stft_worker(args):
    f, fs, n_fft, hop_length = args
    x = load_and_normalize(f, fs)
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length, window="hamming"))
    return S


def get_stft_matrices(audio_dir, fs, n_fft=None, hop_length=None, n_workers=None):
    n_fft = n_fft or round(0.025 * fs)
    hop_length = hop_length or n_fft // 2
    files = sorted(glob.glob(os.path.join(audio_dir, "*.wav")))
    n_workers = n_workers or max(1, cpu_count() - 1)
    args = [(f, fs, n_fft, hop_length) for f in files]
    with Pool(n_workers) as pool:
        matrices = list(tqdm(pool.imap(_stft_worker, args, chunksize=32),
                              total=len(files), desc=f"STFT ({os.path.basename(audio_dir)})"))
    return matrices, files


def train_and_evaluate_itw(specs, labels_int, epochs=200, batch_size=32, lr=1e-3, print_every=20,
                            patience=15, num_workers=4, title="CNN", cm_save_path=None, random_state=42):
    print(f"\n===== {title} =====")
    torch.manual_seed(random_state)

    dataset = SpecDataset(specs, labels_int)

    idx_train, idx_val = train_test_split(
        np.arange(len(dataset)), test_size=0.2, stratify=labels_int, random_state=random_state)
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
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_scores.extend(probs.cpu().numpy())

    final_acc = accuracy_score(all_labels, all_preds)
    eer = compute_eer(all_labels, all_scores)
    print(f"\nFinal {title} val accuracy: {final_acc:.4f}  EER: {eer*100:.2f}%")

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['real', 'fake'])
    fig, ax = plt.subplots()
    disp.plot(cmap='Blues', ax=ax)
    ax.set_title(f'{title} Confusion Matrix')
    if cm_save_path:
        fig.savefig(cm_save_path, bbox_inches='tight')
    plt.close(fig)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_acc, eer, cm, epoch_log


def run_scenario_itw(freq_max, all_mats, labels_int, n_filters=40, fs=16000, cm_save_dir="."):
    n_freq_bins = all_mats[0].shape[0]
    filterbank = build_filterbank(fs, n_freq_bins, n_filters=n_filters, f_max=freq_max)
    filtered_specs = [filterbank @ mat for mat in all_mats]
    db_specs = [20 * np.log10(np.abs(s) + np.finfo(np.float32).eps) for s in filtered_specs]
    del filtered_specs
    gc.collect()

    tag = f"tri-{SCALE} / STFT / 0-{freq_max // 1000}kHz (dB)"
    acc, eer, cm, log = train_and_evaluate_itw(
        db_specs, labels_int, title=tag,
        cm_save_path=os.path.join(cm_save_dir, f"cm_itw_{SCALE}_0-{freq_max // 1000}kHz.png"))

    del db_specs
    gc.collect()

    return {"freq_max": freq_max, "acc": acc, "eer": eer, "cm": cm, "log": log}


def _write_result_itw(fh, result):
    tag = f"[{SCALE} / 0-{result['freq_max'] // 1000}kHz]"
    fh.write(f"\n{tag}\n")
    for line in result["log"]:
        fh.write(f"  {line}\n")
    fh.write(f"  accuracy: {result['acc']:.4f}\n")
    fh.write(f"  EER: {result['eer']*100:.2f}%\n")
    fh.write("  confusion matrix (rows=true, cols=pred, order=[real, fake]):\n")
    for row in result["cm"]:
        fh.write("    " + " ".join(f"{v:6d}" for v in row) + "\n")
    fh.write("-" * 50 + "\n")
    fh.flush()


def run_all_itw(log_path="tri_erb_results_itw.txt", n_filters=40, fs=16000):
    """STFT is computed exactly once (real, fake) and reused across all
    freq_max scenarios for the ERB scale. Everything (raw STFT, filtered
    features) is freed at the end of this function so nothing carries
    over into the ASVspoof run."""
    all_mats_real, _ = get_stft_matrices(AUDIO_DIR_REAL, fs)
    all_mats_fake, _ = get_stft_matrices(AUDIO_DIR_FAKE, fs)
    labels_int = [0] * len(all_mats_real) + [1] * len(all_mats_fake)
    all_mats = all_mats_real + all_mats_fake
    del all_mats_real, all_mats_fake
    gc.collect()

    with open(log_path, "w") as fh:
        fh.write("ERB triangular filterbank — In-the-Wild, across frequency ranges\n")
        fh.write(f"n_filters={n_filters}, fs={fs}, freq_ranges={FREQ_RANGES}\n")
        fh.write("=" * 50 + "\n")

    for freq_max in FREQ_RANGES:
        result = run_scenario_itw(freq_max, all_mats, labels_int, n_filters=n_filters, fs=fs)

        with open(log_path, "a") as fh:
            _write_result_itw(fh, result)

        del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del all_mats, labels_int
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nITW scenarios complete. Results written to {log_path}")


# ================================================================= ASVspoof2019 LA
def load_asvspoof_protocol(protocol_path, fraction=1.0, seed=42):
    """ASVspoof2019 LA protocol format (space-separated):
        speaker_id  filename  -  system_id  key
    key is 'bonafide' or 'spoof'. Returns (files, labels_int) in protocol
    file order, label 0 = bonafide, 1 = spoof."""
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


def _stft_filtered_worker(args):
    f, fs, n_fft, hop_length, filterbank = args
    x = load_and_normalize(f, fs)
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length, window="hamming")).astype(np.float32, copy=False)
    del x
    filtered = filterbank @ S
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


def compute_det_curve(target_scores, nontarget_scores):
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
    if cost_model is None:
        cost_model = {
            "Pspoof": 0.05, "Ptar": 0.95 * 0.99, "Pnon": 0.95 * 0.01,
            "Cmiss_cm": 1, "Cfa_cm": 10, "Cmiss_asv": 1, "Cfa_asv": 10,
        }

    pmiss_cm, pfa_cm, _ = compute_det_curve(bonafide_scores, spoof_scores)

    C1 = cost_model["Ptar"] * (cost_model["Cmiss_cm"] - cost_model["Cmiss_asv"] * Pmiss_asv) - \
         cost_model["Pnon"] * cost_model["Cfa_asv"] * Pfa_asv
    C2 = cost_model["Cfa_cm"] * cost_model["Pspoof"] * (1 - Pmiss_spoof_asv)

    if C1 < 0 or C2 < 0:
        raise ValueError(
            "Negative tDCF cost weights — check ASV error rates / cost model "
            "(C1={:.4f}, C2={:.4f}).".format(C1, C2))

    tdcf = C1 * pmiss_cm + C2 * pfa_cm
    tdcf_norm = tdcf / min(C1, C2)

    return float(np.min(tdcf_norm))


def load_dataset_split(split, freq_max, n_filters, fs, fraction=DATASET_FRACTION):
    files, labels_int = load_asvspoof_protocol(_SPLIT_PROTOCOLS[split], fraction=fraction)
    paths = [os.path.join(_SPLIT_AUDIO_DIRS[split], f + ASVSPOOF_AUDIO_EXT) for f in files]

    n_fft = round(0.025 * fs)
    hop_length = n_fft // 2
    n_freq_bins = n_fft // 2 + 1
    filterbank = build_filterbank(fs, n_freq_bins, n_filters=n_filters, f_max=freq_max)
    db_specs = get_stft_filtered_matrices_from_paths(paths, fs, filterbank, n_fft, hop_length)

    return db_specs, labels_int


def train_and_evaluate_asv(train_ds, dev_ds, eval_ds,
                            epochs=200, batch_size=32, lr=1e-3, print_every=20, patience=15,
                            num_workers=4, title="CNN", cm_save_path=None, random_state=42):
    print(f"\n===== {title} =====")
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
        # that just always predicts spoof.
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
            probs = torch.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_scores.extend(probs.cpu().numpy())

    final_acc = accuracy_score(all_labels, all_preds)
    eer = compute_eer(all_labels, all_scores)

    all_labels_arr = np.array(all_labels)
    all_scores_arr = np.array(all_scores)
    cm_bonafide_dir = 1.0 - all_scores_arr
    bona_scores = cm_bonafide_dir[all_labels_arr == 0]
    spoof_scores = cm_bonafide_dir[all_labels_arr == 1]
    min_tdcf = compute_min_tdcf(bona_scores, spoof_scores)

    print(f"\nFinal {title} EVAL: accuracy={final_acc:.4f}  EER={eer*100:.2f}%  min-tDCF={min_tdcf:.4f}")

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['bonafide', 'spoof'])
    fig, ax = plt.subplots()
    disp.plot(cmap='Blues', ax=ax)
    ax.set_title(f'{title} Confusion Matrix (eval)')
    if cm_save_path:
        fig.savefig(cm_save_path, bbox_inches='tight')
    plt.close(fig)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_acc, eer, min_tdcf, cm, epoch_log


def run_scenario_asv(freq_max, n_filters=40, fs=16000, cm_save_dir="."):
    """Loads and filters train/dev/eval fresh for this freq_max — audio is
    re-read and re-STFT'd once per scenario so peak memory only ever holds
    one scenario's filtered features rather than the full raw STFT for
    all three splits at once."""
    train_specs, train_labels = load_dataset_split("train", freq_max, n_filters, fs)
    train_ds = SpecDataset(train_specs, train_labels)
    del train_specs
    gc.collect()

    dev_specs, dev_labels = load_dataset_split("dev", freq_max, n_filters, fs)
    dev_ds = SpecDataset(dev_specs, dev_labels)
    del dev_specs
    gc.collect()

    eval_specs, eval_labels = load_dataset_split("eval", freq_max, n_filters, fs)
    eval_ds = SpecDataset(eval_specs, eval_labels)
    del eval_specs
    gc.collect()

    tag = f"{SCALE} / 0-{freq_max // 1000}kHz (dB)"
    acc, eer, tdcf, cm, log = train_and_evaluate_asv(
        train_ds, dev_ds, eval_ds, title=tag,
        cm_save_path=os.path.join(cm_save_dir, f"cm_asv_{SCALE}_0-{freq_max // 1000}kHz.png"))

    del train_ds, dev_ds, eval_ds
    gc.collect()

    return {"freq_max": freq_max, "acc": acc, "eer": eer, "tdcf": tdcf, "cm": cm, "log": log}


def _write_result_asv(fh, result):
    tag = f"[{SCALE} / 0-{result['freq_max'] // 1000}kHz]"
    fh.write(f"\n{tag}\n")
    for line in result["log"]:
        fh.write(f"  {line}\n")
    fh.write(f"  accuracy: {result['acc']:.4f}\n")
    fh.write(f"  EER: {result['eer']*100:.2f}%\n")
    fh.write(f"  min-tDCF: {result['tdcf']:.4f}\n")
    fh.write("  confusion matrix (rows=true, cols=pred, order=[bonafide, spoof]):\n")
    for row in result["cm"]:
        fh.write("    " + " ".join(f"{v:6d}" for v in row) + "\n")
    fh.write("-" * 50 + "\n")
    fh.flush()


def run_all_asv(log_path="asvspoof_erb_freqrange_results.txt", n_filters=40, fs=16000):
    with open(log_path, "w") as fh:
        fh.write("ASVspoof2019 LA — ERB filterbank across frequency ranges\n")
        fh.write(f"n_filters={n_filters}, fs={fs}, freq_ranges={FREQ_RANGES}\n")
        fh.write("=" * 50 + "\n")

    for freq_max in FREQ_RANGES:
        result = run_scenario_asv(freq_max, n_filters=n_filters, fs=fs)

        with open(log_path, "a") as fh:
            _write_result_asv(fh, result)

        del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nASVspoof scenarios complete. Results written to {log_path}")


# ================================================================= main
if __name__ == "__main__":
    run_all_itw()          # 1) In-the-Wild, ERB scale, all freq ranges
    gc.collect()            # 2) drop everything ITW before starting ASV
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    run_all_asv()           # 3) ASVspoof2019 LA, ERB scale, all freq ranges