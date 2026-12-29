
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


TARGET_SAMPLE_RATE = 16000


def load_audio(file_path: str | Path) -> tuple[np.ndarray, int]:
    """
    Load an audio file as mono audio.

    Returns:
        audio: Mono audio waveform.
        sample_rate: Original sample rate.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    audio, sample_rate = sf.read(file_path, dtype="float32")

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {file_path}")

    # Convert stereo/multichannel audio to mono.
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    if audio.ndim != 1:
        raise ValueError("Unsupported audio dimensions.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite values.")

    return audio, sample_rate


def resample_audio(
    audio: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """
    Resample audio to the target sample rate.
    """
    if original_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive.")

    if original_sample_rate == target_sample_rate:
        return audio.astype(np.float32)

    resampled = librosa.resample(
        y=audio,
        orig_sr=original_sample_rate,
        target_sr=target_sample_rate,
    )

    return resampled.astype(np.float32)


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """
    Peak-normalize audio while preserving silence.
    """
    peak = np.max(np.abs(audio))

    if peak == 0:
        return audio.astype(np.float32)

    return (audio / peak).astype(np.float32)


def preprocess_audio(
    file_path: str | Path,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """
    Complete preprocessing pipeline.

    1. Load audio.
    2. Convert to mono.
    3. Resample to target sample rate.
    4. Normalize amplitude.

    Returns:
        Processed waveform and target sample rate.
    """
    audio, original_sample_rate = load_audio(file_path)

    audio = resample_audio(
        audio,
        original_sample_rate,
        target_sample_rate,
    )

    audio = normalize_audio(audio)

    return audio, target_sample_rate


def save_processed_audio(
    audio: np.ndarray,
    sample_rate: int,
    output_path: str | Path,
) -> None:
    """
    Save processed audio as a WAV file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sf.write(output_path, audio, sample_rate, subtype="PCM_16")
