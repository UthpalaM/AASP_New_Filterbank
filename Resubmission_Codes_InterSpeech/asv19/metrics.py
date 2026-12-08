"""Official ASVspoof 2019 EER / min t-DCF logic."""
import os, numpy as np
import config as C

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

def min_tdcf(bona_cm, spoof_cm, Pfa_asv, Pmiss_asv, Pmiss_spoof_asv, c=C.COST):
    Pmiss_cm, Pfa_cm, _ = compute_det_curve(bona_cm, spoof_cm)
    C1 = c["Ptar"] * (c["Cmiss_cm"] - c["Cmiss_asv"] * Pmiss_asv) - c["Pnon"] * c["Cfa_asv"] * Pfa_asv
    C2 = c["Cfa_cm"] * c["Pspoof"] * (1 - Pmiss_spoof_asv)
    t = (C1 * Pmiss_cm + C2 * Pfa_cm) / np.minimum(C1, C2)
    return t.min()

def asv_params(subset):
    tar, non, spf = [], [], []
    with open(os.path.join(C.ASV_DIR, C.ASV_SCORES[subset])) as f:
        for ln in f:
            p = ln.split(); sc = float(p[-1])
            if "target" in p[:-1]: tar.append(sc)
            elif "nontarget" in p[:-1]: non.append(sc)
            elif "spoof" in p[:-1]: spf.append(sc)
    tar, non, spf = map(np.array, (tar, non, spf))
    _, thr = compute_eer(tar, non)
    return (np.mean(non >= thr), np.mean(tar < thr), np.mean(spf < thr))  # Pfa, Pmiss, Pmiss_spoof
