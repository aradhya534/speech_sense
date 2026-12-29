
import numpy as np
import pytest

from src.features.extractors import (
    extract_mfcc,
    extract_mfcc_deltas,
    extract_log_mel,
    extract_statistical_features,
)


@pytest.fixture
def sample_audio():
    sample_rate = 16000
    duration = 3
    time = np.linspace(
        0,
        duration,
        sample_rate * duration,
        endpoint=False,
    )

    audio = (
        0.5 * np.sin(2 * np.pi * 220 * time)
        + 0.2 * np.sin(2 * np.pi * 440 * time)
    )

    return audio.astype(np.float32), sample_rate


def test_extract_mfcc(sample_audio):
    audio, sample_rate = sample_audio

    features = extract_mfcc(audio, sample_rate)

    assert features.shape[0] == 40
    assert features.shape[1] > 0
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_extract_mfcc_deltas(sample_audio):
    audio, sample_rate = sample_audio

    mfcc, delta, delta_delta = extract_mfcc_deltas(
        audio, sample_rate
    )

    assert mfcc.shape == delta.shape == delta_delta.shape
    assert mfcc.shape[0] == 40
    assert np.isfinite(delta).all()
    assert np.isfinite(delta_delta).all()


def test_extract_log_mel(sample_audio):
    audio, sample_rate = sample_audio

    features = extract_log_mel(audio, sample_rate)

    assert features.shape[0] == 64
    assert features.shape[1] > 0
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_extract_statistical_features(sample_audio):
    audio, sample_rate = sample_audio

    features = extract_statistical_features(audio, sample_rate)

    assert features.shape == (240,)
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_empty_audio_raises_error():
    with pytest.raises(ValueError):
        extract_mfcc(np.array([], dtype=np.float32), 16000)


def test_invalid_sample_rate_raises_error(sample_audio):
    audio, _ = sample_audio

    with pytest.raises(ValueError):
        extract_mfcc(audio, 0)
