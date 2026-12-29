import numpy as np
import soundfile as sf

from src.preprocessing.audio_processor import (
    load_audio,
    resample_audio,
    normalize_audio,
    preprocess_audio,
)

def test_load_audio(tmp_path):
    sample_rate = 48000
    audio = np.random.default_rng(42).uniform(
        -0.5, 0.5, sample_rate
    ).astype(np.float32)

    file_path = tmp_path / "test.wav"
    sf.write(file_path, audio, sample_rate)

    loaded_audio, loaded_sr = load_audio(file_path)

    assert loaded_sr == sample_rate
    assert loaded_audio.ndim == 1

def test_resample_audio():
    original_sr = 48000
    target_sr = 16000

    audio = np.random.default_rng(42).uniform(
        -0.5, 0.5, original_sr
    ).astype(np.float32)

    result = resample_audio(audio, original_sr, target_sr)

    assert len(result) == target_sr
    assert result.dtype == np.float32

def test_normalize_audio():
    audio =np.array([0.2, -0.5, 0.1], dtype=np.float32)

    normalized = normalize_audio(audio)

    assert np.max(np.abs(normalized)) == 1.0

def test_normalize_silence():
    audio = np.zeros(1000, dtype=np.float32)

    normalized = normalize_audio(audio)
    assert np.all(normalized == 0)

def test_preprocess_audio(tmp_path):
    sample_rate = 48000

    time = np.linspace(
        0,1, sample_rate, endpoint=False
    )

    audio = n=(0.5*np.sin(2*np.pi*400*time)).astype(
        np.float32
    )

    file_path = tmp_path / "sample.wav"
    sf.write(file_path, audio, sample_rate)

    processed, processed_sr = preprocess_audio(file_path)

    assert processed_sr == 16000
    assert len(processed) == 16000
    assert np.isfinite(processed).all()
    assert np.max(np.abs(processed)) <= 1.0

