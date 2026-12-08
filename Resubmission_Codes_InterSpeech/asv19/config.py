"""All paths and hyper-parameters. Edit here only."""
import os

# ---- paths ----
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
OUT_DIR = "."            # where scores_<kind>_<subset>.txt go
N_JOBS = -2

# ---- GMM ----
N_MIX = 512
EM_ITERS = 20
MAX_TRAIN_FRAMES = 3_000_000   # None = use all frames
SEED = 0

# ---- t-DCF cost model (ASVspoof 2019) ----
COST = dict(Pspoof=0.05, Cmiss_asv=1, Cfa_asv=10, Cmiss_cm=1, Cfa_cm=10)
COST["Ptar"] = (1 - COST["Pspoof"]) * 0.99
COST["Pnon"] = (1 - COST["Pspoof"]) * 0.01
