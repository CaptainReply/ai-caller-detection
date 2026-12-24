"""Audio processing shared by every clip, real and fake (report, section 4).

process(path) -> (clean16k, phone16k)
  1. decode, mono, resample to 16 kHz (soxr via librosa)
  2. keep the first 4.0 s, as VoxENES did to its clips, so training clips and test clips have
     the same length pattern (otherwise "long clip = real" would be a shortcut)
  3. trim leading/trailing silence, librosa top_db=40 (also removes VoxENES zero-padding)
  4. RMS normalise to -26 dBFS (peak-limited to 0.99 by scaling down, the same rule for all)
  5a. clean version: as is
  5b. phone version: 4th-order Butterworth high-pass 300 Hz + low-pass 3400 Hz (causal, like a
      real channel filter) -> resample to 8 kHz -> G.711 mu-law encode with ffmpeg pcm_mulaw ->
      decode -> resample back to 16 kHz (the detector only accepts 16 kHz)

fix_length(x) is applied when the clip is fed to the model: first 64,600 samples, and shorter
clips repeated end to end, as DF Arena's own feature extractor does (it never zero-pads).
"""
from __future__ import annotations

import io
import subprocess

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

SR = 16000
PHONE_SR = 8000
MAX_IN = 4 * SR  # step 2
MODEL_LEN = 64600  # DF Arena input length (4.04 s)
TARGET_DBFS = -26.0

_SOS_HP = butter(4, 300, btype="highpass", fs=SR, output="sos")
_SOS_LP = butter(4, 3400, btype="lowpass", fs=SR, output="sos")


def load16k(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return x.astype(np.float32)


def trim(x: np.ndarray) -> np.ndarray:
    y, _ = librosa.effects.trim(x, top_db=40, frame_length=512, hop_length=128)
    return y


def normalise(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)
    y = x * (10 ** (TARGET_DBFS / 20) / rms)
    peak = float(np.max(np.abs(y)))
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def g711_mulaw_roundtrip(x8k: np.ndarray) -> np.ndarray:
    """Encode to G.711 mu-law with ffmpeg's pcm_mulaw, decode with libsndfile."""
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "f32le", "-ar", str(PHONE_SR), "-ac", "1", "-i", "pipe:0",
        "-c:a", "pcm_mulaw", "-f", "wav", "pipe:1",
    ]
    pcm = np.clip(x8k, -1.0, 1.0).astype("<f4").tobytes()
    out = subprocess.run(cmd, input=pcm, capture_output=True, check=True).stdout
    y, sr = sf.read(io.BytesIO(out), dtype="float32")
    assert sr == PHONE_SR
    return y


def phone_channel(x16k: np.ndarray) -> np.ndarray:
    y = sosfilt(_SOS_HP, x16k)
    y = sosfilt(_SOS_LP, y).astype(np.float32)
    y8 = librosa.resample(y, orig_sr=SR, target_sr=PHONE_SR, res_type="soxr_hq")
    y8 = g711_mulaw_roundtrip(y8)
    return librosa.resample(y8, orig_sr=PHONE_SR, target_sr=SR, res_type="soxr_hq").astype(np.float32)


def process(path: str) -> tuple[np.ndarray, np.ndarray]:
    x = load16k(path)[:MAX_IN]
    x = trim(x)
    if len(x) < SR // 4:  # under 0.25 s of speech: unusable
        raise ValueError(f"too short after trim: {len(x)} samples")
    x = normalise(x)
    return x, phone_channel(x)


def fix_length(x: np.ndarray, n: int = MODEL_LEN) -> np.ndarray:
    """DF Arena's own padding: truncate, or tile the clip end to end (never zero-pad)."""
    if len(x) >= n:
        return x[:n]
    reps = n // len(x) + 1
    return np.tile(x, reps)[:n]
