import librosa
import numpy as np
from scipy.ndimage import standard_deviation

#feature extraction configuration
N_MFCC = 40
N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160
FMIN = 20
FMAX = 7600

def _validate_audio(audio: np.ndarray, sample_rate: int)-> None:
    """validate audio before feature extraction"""
    if not isinstance(audio, np.ndarray):
        raise TypeError("Audio must be a numpy array.")
    if audio.ndim != 1:
        raise ValueError("Audio must be one dimensional.")
    if audio.size == 0:
        raise ValueError("audo contains NaN or infinite values.")
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

def extract_mfcc(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """extract MFCCs with shape (n_mfcc, time_frames)"""
    _validate_audio(audio, sample_rate)
    features = librosa.feature.mfcc(
        y=audio.astype(np.float32),
        sr=sample_rate,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
    )
    return features.astype(np.float32)

def extract_mfcc_deltas(audio: np.ndarray, sample_rate: int) -> tuple:
    """extract MFCC,delta and delta-delta features"""
    mfcc = extract_mfcc(audio, sample_rate)
    delta = librosa.feature.delta(mfcc, order=1)
    delta_delta = librosa.feature.delta(mfcc, order=2)

    return (
        mfcc,
        delta.astype(np.float32),
        delta_delta.astype(np.float32),
    )

def extract_log_mel(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Extract a log-Mel spectrogram with shape (n_mels, time_frames)."""
    _validate_audio(audio, sample_rate)
    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio.astype(np.float32),
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel_spectrogram, ref=1.0)

    return log_mel.astype(np.float32)

def summarize_feature_sequences(
    mfcc: np.ndarray,
    delta: np.ndarray,
    delta_delta: np.ndarray,
) -> np.ndarray:
    """Convert MFCC sequences into a fixed-length statistical vector."""
    if mfcc.shape != delta.shape or mfcc.shape != delta_delta.shape:
        raise ValueError("MFCC and delta feature shapes must match.")

    if mfcc.ndim != 2 or mfcc.shape[1] == 0:
        raise ValueError("Feature sequences must be non-empty 2D arrays.")

    combined = np.concatenate([mfcc, delta, delta_delta], axis=0)

    means = np.mean(combined, axis=1)
    standard_deviations = np.std(combined, axis=1)

    return np.concatenate([means, standard_deviations]).astype(np.float32)


def extract_statistical_features(
    audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Extract a 240-dimensional feature vector for classical ML."""
    mfcc, delta, delta_delta = extract_mfcc_deltas(audio, sample_rate)

    return summarize_feature_sequences(mfcc, delta, delta_delta)
