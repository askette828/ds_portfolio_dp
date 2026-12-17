"""Experimental audio-to-X1..X12 demonstration; UCI extraction settings are unknown."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.signal import resample_poly, stft
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]


def extract_features(path: Path) -> pd.DataFrame:
    sr, audio = wavfile.read(path)
    audio = audio.astype(np.float64)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio / (np.max(np.abs(audio)) + 1e-12)
    if sr != 16000:
        from math import gcd
        factor = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // factor, sr // factor)
        sr = 16000
    if not np.isfinite(audio).all() or len(audio) < sr // 5:
        raise ValueError("Audio must contain at least 0.2 seconds of finite samples")
    active = np.flatnonzero(np.abs(audio) > max(np.max(np.abs(audio)) * 0.02, 1e-4))
    if len(active) == 0:
        raise ValueError("Insufficient speech after trimming")
    clip = audio[active[0]:active[-1] + 1][:sr]
    if len(clip) < sr // 5:
        raise ValueError("Insufficient speech after trimming")
    _, _, z = stft(clip, fs=sr, nperseg=400, noverlap=240, nfft=512)
    power = np.abs(z) ** 2
    mel = lambda hz: 2595 * np.log10(1 + np.asarray(hz) / 700)
    inv_mel = lambda m: 700 * (10 ** (np.asarray(m) / 2595) - 1)
    hz_points = inv_mel(np.linspace(mel(0), mel(sr / 2), 42))
    bins = np.floor((512 + 1) * hz_points / sr).astype(int)
    bank = np.zeros((40, power.shape[0]))
    for i in range(40):
        left, middle, right = bins[i:i + 3]
        for j in range(left, middle):
            bank[i, j] = (j - left) / max(middle - left, 1)
        for j in range(middle, min(right, bank.shape[1])):
            bank[i, j] = (right - j) / max(right - middle, 1)
    log_mel = np.log(np.maximum(bank @ power, 1e-12))
    values = dct(log_mel, type=2, axis=0, norm="ortho")[1:13].mean(axis=1)
    return pd.DataFrame([values], columns=[f"X{i}" for i in range(1, 13)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path, help="Local uncompressed PCM WAV recording")
    args = parser.parse_args()
    bundle = joblib.load(ROOT / "results/model.joblib")
    features = extract_features(args.audio)
    if list(features.columns) != bundle["features"]:
        raise ValueError("Saved model feature order is incompatible with X1..X12")
    model = bundle["model"]
    label = bundle["classes"][model.predict(features)[0]]
    result = {"file": str(args.audio), "features": features.iloc[0].round(3).to_dict(),
              "experimental_prediction": label,
              "warning": "UCI did not publish matching MFCC extraction settings. This prediction is not validated for new audio or a foreign/native accent verdict."}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
