
import numpy as np
import pandas as pd
import pytest

from src.data.dataset_loader import load_feature_dataset


def test_load_feature_dataset(tmp_path):
    feature_dir = tmp_path / "features"
    feature_dir.mkdir()

    filenames = ["recording_01.wav", "recording_02.wav"]

    for index, filename in enumerate(filenames):
        np.savez_compressed(
            feature_dir / f"{filename}.npz",
            statistical_features=np.full(
                240, index + 1, dtype=np.float32
            ),
        )

    feature_manifest = pd.DataFrame({
        "filename": filenames,
        "feature_path": [
            f"features/{filename}.npz" for filename in filenames
        ],
        "feature_status": ["success", "success"],
    })

    split_manifest = pd.DataFrame({
        "filename": filenames,
        "emotion": ["happy", "sad"],
        "actor_id": [1, 2],
        "split": ["train", "train"],
    })

    feature_manifest_path = tmp_path / "feature_manifest.csv"
    split_manifest_path = tmp_path / "split_manifest.csv"

    feature_manifest.to_csv(feature_manifest_path, index=False)
    split_manifest.to_csv(split_manifest_path, index=False)

    # The loader resolves relative feature paths against PROJECT_ROOT.
    # Use absolute paths in this test to isolate the loader.
    feature_manifest["feature_path"] = [
        str(feature_dir / f"{filename}.npz")
        for filename in filenames
    ]
    feature_manifest.to_csv(feature_manifest_path, index=False)

    X, y, metadata = load_feature_dataset(
        feature_manifest_path,
        split_manifest_path,
        "train",
    )

    assert X.shape == (2, 240)
    assert y.tolist() == ["happy", "sad"]
    assert len(metadata) == 2
    assert np.isfinite(X).all()


def test_invalid_split_raises_error(tmp_path):
    with pytest.raises(ValueError, match="Invalid split"):
        load_feature_dataset(
            tmp_path / "features.csv",
            tmp_path / "split.csv",
            "testing",
        )
