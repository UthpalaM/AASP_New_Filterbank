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