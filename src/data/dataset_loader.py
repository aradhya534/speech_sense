
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURE_MANIFEST = (
    PROJECT_ROOT / "data" / "metadata" / "feature_manifest.csv"
)

SPLIT_FILES = {
    "speaker_independent": (
        PROJECT_ROOT / "data" / "metadata" / "speaker_independent_split.csv"
    ),
    "random": (
        PROJECT_ROOT / "data" / "metadata" / "random_split.csv"
    ),
}

EXPECTED_FEATURE_DIMENSION = 240

VALID_SPLITS = {"train", "validation", "test"}


def load_feature_dataset(
    feature_manifest_path: str | Path,
    split_manifest_path: str | Path,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load feature vectors and labels for one dataset split.

    Returns:
        X: Feature matrix with shape (samples, 240).
        y: Emotion labels.
        metadata: Recording metadata aligned with X and y.
    """

    if split_name not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split_name}'. "
            f"Choose from {sorted(VALID_SPLITS)}."
        )

    feature_manifest_path = Path(feature_manifest_path)
    split_manifest_path = Path(split_manifest_path)

    if not feature_manifest_path.exists():
        raise FileNotFoundError(feature_manifest_path)

    if not split_manifest_path.exists():
        raise FileNotFoundError(split_manifest_path)

    features_df = pd.read_csv(feature_manifest_path)
    split_df = pd.read_csv(split_manifest_path)

    required_feature_columns = {
        "filename",
        "feature_path",
        "feature_status",
    }

    required_split_columns = {
        "filename",
        "emotion",
        "actor_id",
        "split",
    }

    missing_features = required_feature_columns - set(features_df.columns)
    missing_split = required_split_columns - set(split_df.columns)

    if missing_features:
        raise ValueError(
            f"Feature manifest missing columns: {sorted(missing_features)}"
        )

    if missing_split:
        raise ValueError(
            f"Split manifest missing columns: {sorted(missing_split)}"
        )

    if features_df["filename"].duplicated().any():
        raise ValueError("Duplicate filenames in feature manifest.")

    if split_df["filename"].duplicated().any():
        raise ValueError("Duplicate filenames in split manifest.")

    selected = split_df.loc[
        split_df["split"] == split_name
    ].copy()

    if selected.empty:
        raise ValueError(f"No recordings found for split: {split_name}")

    merged = selected.merge(
        features_df[["filename", "feature_path", "feature_status"]],
        on="filename",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    missing = merged["_merge"] != "both"

    if missing.any():
        filenames = merged.loc[missing, "filename"].tolist()
        raise ValueError(
            f"Missing feature records for: {filenames[:5]}"
        )

    if (merged["feature_status"] != "success").any():
        failed = merged.loc[
            merged["feature_status"] != "success",
            "filename",
        ].tolist()

        raise ValueError(
            f"Feature extraction failed for: {failed[:5]}"
        )

    if merged["feature_path"].isna().any():
        raise ValueError("Some recordings have no feature paths.")

    X_values = []

    for relative_path in merged["feature_path"]:
        feature_path = Path(relative_path)

        if not feature_path.is_absolute():
            feature_path = PROJECT_ROOT / feature_path

        if not feature_path.exists():
            raise FileNotFoundError(
                f"Feature file not found: {feature_path}"
            )

        with np.load(feature_path) as feature_data:
            if "statistical_features" not in feature_data:
                raise ValueError(
                    f"Missing statistical_features in {feature_path}"
                )

            vector = feature_data["statistical_features"]

        if vector.shape != (EXPECTED_FEATURE_DIMENSION,):
            raise ValueError(
                f"Invalid feature shape in {feature_path}: {vector.shape}"
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                f"Non-finite feature values in {feature_path}"
            )

        X_values.append(vector.astype(np.float32))

    X = np.stack(X_values)
    y = merged["emotion"].to_numpy()

    metadata = merged.drop(columns=["_merge"]).reset_index(drop=True)

    return X, y, metadata


def load_experiment(
    experiment: str = "speaker_independent",
) -> dict:
    """Load train, validation and test datasets for an experiment."""

    if experiment not in SPLIT_FILES:
        raise ValueError(
            f"Unknown experiment '{experiment}'. "
            f"Choose from {list(SPLIT_FILES)}."
        )

    split_manifest = SPLIT_FILES[experiment]

    datasets = {}

    for split_name in ("train", "validation", "test"):
        X, y, metadata = load_feature_dataset(
            feature_manifest_path=FEATURE_MANIFEST,
            split_manifest_path=split_manifest,
            split_name=split_name,
        )

        datasets[split_name] = {
            "X": X,
            "y": y,
            "metadata": metadata,
        }

    return datasets
