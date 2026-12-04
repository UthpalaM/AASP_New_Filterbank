import librosa
import numpy as np

def extract_features(wav_path):
    y, sr = librosa.load(wav_path, sr=16000)

    # 20 MFCCs
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=20,
        n_fft=512,
        hop_length=160,
        win_length=400
    )

    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    feats = np.concatenate(
        [mfcc, delta, delta2],
        axis=0
    )

    return feats.T   # [frames, 60]

#################################################################
import os

def load_folder(folder, max_files=100):

    X = []

    wav_files = [
        f for f in os.listdir(folder)
        if f.endswith(".wav")
    ]

    wav_files = wav_files[:max_files]

    print(f"Loading {len(wav_files)} files from {folder}")

    for file in wav_files:

        feats = extract_features(
            os.path.join(folder, file)
        )

        X.append(feats)

    return np.vstack(X)

#################################################################################
from sklearn.mixture import GaussianMixture

AUDIO_DIR_REAL = "/home/uthpala/Uthpala/Workspace/Datasets/release_in_the_wild/real"
AUDIO_DIR_FAKE = "/home/uthpala/Uthpala/Workspace/Datasets/release_in_the_wild/fake"

# Bonafide frames
X_bonafide = load_folder(AUDIO_DIR_REAL, max_files=100)

# Spoof frames
X_spoof = load_folder(AUDIO_DIR_FAKE, max_files=100)

gmm_bonafide = GaussianMixture(
    n_components=512,
    covariance_type='diag',
    max_iter=200,
    random_state=42
)

gmm_spoof = GaussianMixture(
    n_components=512,
    covariance_type='diag',
    max_iter=200,
    random_state=42
)

print("Bonafide shape:", X_bonafide.shape)
print("Spoof shape:", X_spoof.shape)

print("Training bonafide GMM...")
gmm_bonafide.fit(X_bonafide)

print("Training spoof GMM...")
gmm_spoof.fit(X_spoof)


######################################################
def score_utterance(wav_path):

    feats = extract_features(wav_path)

    score_bonafide = gmm_bonafide.score(feats)
    score_spoof = gmm_spoof.score(feats)

    llr = score_bonafide - score_spoof

    return llr

def predict(wav_path):

    llr = score_utterance(wav_path)

    if llr > 0:
        return "bonafide"
    else:
        return "spoof"


test_file = os.path.join(
    AUDIO_DIR_FAKE,
    os.listdir(AUDIO_DIR_FAKE)[0]
)

test_file = os.path.join(
    AUDIO_DIR_FAKE,
    os.listdir(AUDIO_DIR_FAKE)[0]
)

print(predict(test_file))