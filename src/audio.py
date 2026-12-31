"""Signal processing shared by training and the PUBG course demo."""

from functools import lru_cache
from math import gcd
from pathlib import Path
from threading import Lock

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16_000
CLIP_SECONDS = 3
CLIP_SAMPLES = SR * CLIP_SECONDS
FRAME = 400
HOP = 160
FFT = 512
MELS = 64
MFCCS = 13
ROLLOFF = 0.85
ACOUSTIC_NAMES = ("rms", "zcr", "peak", "spectral_centroid", "spectral_bandwidth", "spectral_rolloff")
DECODE_LOCK = Lock()


class AudioError(ValueError):
    """An audio file could not be read or has an invalid waveform."""


def decode_audio(path):
    path = Path(path)
    if path.suffix.lower() not in {".mp3", ".wav", ".flac", ".ogg"}:
        raise AudioError("请选择有效的 MP3、WAV、FLAC 或 OGG 音频文件")
    try:
        # Some packaged libsndfile MP3 backends crash when opened by multiple Python threads.
        with DECODE_LOCK:
            frames, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise AudioError(f"无法解码音频 {path.name}（{exc}）") from exc
    if not frames.size or sample_rate <= 0 or not np.isfinite(frames).all():
        raise AudioError(f"音频为空或采样无效（{path.name}）")
    return frames, sample_rate


def to_mono(frames, sample_rate):
    signal = np.asarray(frames, dtype=np.float32).mean(axis=1)
    if sample_rate != SR:
        factor = gcd(sample_rate, SR)
        signal = resample_poly(signal, SR // factor, sample_rate // factor)
    return np.ascontiguousarray(signal, dtype=np.float32)


def load_audio(path):
    """Return the full mono waveform without normalizing its amplitude."""
    return to_mono(*decode_audio(path))


def fit_length(signal):
    """Crop a fixed window around the highest-energy 25 ms frame or right-pad."""
    signal = np.asarray(signal, dtype=np.float32)
    if len(signal) <= CLIP_SAMPLES:
        return np.pad(signal, (0, CLIP_SAMPLES - len(signal)))
    energy = np.mean(_frames(signal) ** 2, axis=1)
    center = int(np.argmax(energy)) * HOP + FRAME // 2
    start = min(max(0, center - CLIP_SAMPLES // 2), len(signal) - CLIP_SAMPLES)
    return np.ascontiguousarray(signal[start:start + CLIP_SAMPLES])


def _frames(signal):
    if len(signal) < FRAME:
        signal = np.pad(signal, (0, FRAME - len(signal)))
    return np.lib.stride_tricks.sliding_window_view(signal, FRAME)[::HOP]


WINDOW = np.hanning(FRAME).astype(np.float32)
FREQUENCIES = np.fft.rfftfreq(FFT, d=1 / SR)


def _magnitude(frames):
    return np.abs(np.fft.rfft(frames * WINDOW, n=FFT, axis=1)).astype(np.float32)


def _mel_frequency(hertz):
    return 2595 * np.log10(1 + hertz / 700)


@lru_cache(maxsize=1)
def _mel_bank():
    mel_edges = np.linspace(_mel_frequency(20), _mel_frequency(SR / 2), MELS + 2)
    low, center, high = np.lib.stride_tricks.sliding_window_view(
        700 * (10 ** (mel_edges / 2595) - 1), 3
    ).T[:, :, np.newaxis]
    ascending = (FREQUENCIES - low) / (center - low)
    descending = (high - FREQUENCIES) / (high - center)
    return np.maximum(0, np.minimum(ascending, descending)).astype(np.float32)


def _log_power(magnitude):
    power = (magnitude / WINDOW.sum()) ** 2
    mel_power = _mel_bank() @ power.T
    return (10 * np.log10(np.maximum(mel_power, 1e-10))).astype(np.float32)


def log_mel(signal):
    """Return the fixed CNN input as [mel bins, frames] in the range [0, 1]."""
    decibels = _log_power(_magnitude(_frames(fit_length(signal))))
    return np.clip((decibels + 85) / 90, 0, 1).astype(np.float32)


@lru_cache(maxsize=1)
def _dct_basis():
    coefficients = np.arange(MFCCS)[:, np.newaxis]
    channels = np.arange(MELS) + 0.5
    transform = np.cos(np.pi * coefficients * channels / MELS) * np.sqrt(2 / MELS)
    transform[0] /= np.sqrt(2)
    return transform.astype(np.float32)


def mfcc_matrix(signal):
    """Return orthonormal DCT-II coefficients of the full log-Mel sequence."""
    return _dct_basis() @ _log_power(_magnitude(_frames(signal)))


def frame_features(frames, magnitude):
    """Compute six frame-level statistics explicitly with NumPy and an FFT."""
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    signs = np.signbit(frames)
    zcr = np.count_nonzero(signs[:, 1:] != signs[:, :-1], axis=1) / FRAME
    peak = np.max(np.abs(frames), axis=1)

    mass = np.sum(magnitude, axis=1)
    normalized = np.divide(
        magnitude, mass[:, None], out=np.zeros_like(magnitude), where=mass[:, None] > 0
    )
    centroid = normalized @ FREQUENCIES
    centered_frequencies = FREQUENCIES - centroid[:, None]
    bandwidth = np.sqrt(np.sum(normalized * centered_frequencies ** 2, axis=1))
    rolloff_bins = (np.cumsum(magnitude, axis=1) >= ROLLOFF * mass[:, None]).argmax(axis=1)
    rolloff = FREQUENCIES[rolloff_bins]
    return dict(zip(ACOUSTIC_NAMES, (rms, zcr, peak, centroid, bandwidth, rolloff)))


def features(signal, mfcc=True):
    frames = _frames(signal)
    magnitude = _magnitude(frames)
    statistics = frame_features(frames, magnitude)
    if mfcc:
        coefficients = _dct_basis() @ _log_power(magnitude)
        statistics.update({f"mfcc_{i + 1:02d}": values for i, values in enumerate(coefficients)})
    result = {"duration": float(len(signal) / SR)}
    for name, values in statistics.items():
        result[f"{name}_mean"] = float(np.mean(values))
        result[f"{name}_std"] = float(np.std(values))
    return result


def waveform_spectrum(signal):
    """Return time axis/waveform and frequency axis for the full-clip FFT."""
    samples = np.asarray(signal, dtype=np.float32)
    fft = np.fft.rfft(samples * np.hanning(len(samples)))
    magnitude = np.abs(fft) / max(1, len(samples) / 2)
    decibels = 20 * np.log10(np.maximum(1e-8, magnitude))
    return np.arange(len(samples)) / SR, samples, np.fft.rfftfreq(len(samples), 1 / SR), decibels


def librosa_reference(signal):
    """Quantify the manual RMS and spectral-centroid differences using Librosa."""
    import librosa

    frames = _frames(signal)
    magnitude = _magnitude(frames)
    ours = frame_features(frames, magnitude)
    ref_rms = librosa.feature.rms(y=signal, frame_length=FRAME, hop_length=HOP, center=False)[0]
    ref_centroid = librosa.feature.spectral_centroid(S=magnitude.T, freq=FREQUENCIES)[0]
    return {
        "rms_max_abs_error": float(np.max(np.abs(ours["rms"] - ref_rms))),
        "spectral_centroid_max_abs_error_hz": float(
            np.max(np.abs(ours["spectral_centroid"] - ref_centroid))
        ),
    }
