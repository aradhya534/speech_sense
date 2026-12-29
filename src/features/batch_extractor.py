
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.audio_processor import load_audio
from src.features.extractors import (
    extract_mfcc_deltas,
    extract_log_mel,
    summarize_feature_sequences,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_MANIFEST = PROJECT_ROOT / "data" / "metadata" / "processed_manifest.csv"

FEATURE_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "features" / "ravdess_speech"
)

OUTPUT_MANIFEST = (
    PROJECT_ROOT / "data" / "metadata" / "feature_manifest.csv"
)

ERROR_REPORT = (
    PROJECT_ROOT / "data" / "metadata" / "feature_extraction_errors.csv"
)

EXPECTED_SAMPLE_RATE = 16000


def resolve_project_path(path_value: str) -> Path:
    """Resolve an absolute or project-relative path."""
    path = Path(path_value)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def extract_features_for_recording(row: pd.Series) -> dict:
    """Extract and save all feature representations for one recording."""

    processed_path = resolve_project_path(row["processed_path"])

    audio, sample_rate = load_audio(processed_path)

    if sample_rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_RATE} Hz, got {sample_rate} Hz."
        )

    mfcc, delta, delta_delta = extract_mfcc_deltas(audio, sample_rate)

    log_mel = extract_log_mel(audio, sample_rate)

    statistical = summarize_feature_sequences(
        mfcc,
        delta,
        delta_delta,
    )

    actor_id = int(row["actor_id"])

    output_directory = FEATURE_ROOT / f"Actor_{actor_id:02d}"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / f"{processed_path.stem}.npz"

    np.savez_compressed(
        output_path,
        mfcc=mfcc,
        delta=delta,
        delta_delta=delta_delta,
        log_mel=log_mel,
        statistical_features=statistical,
    )

    return {
        "feature_path": str(output_path.relative_to(PROJECT_ROOT)),
        "mfcc_frames": mfcc.shape[1],
        "log_mel_frames": log_mel.shape[1],
        "statistical_feature_count": statistical.shape[0],
        "feature_status": "success",
        "feature_error": None,
    }


def main() -> None:
    if not INPUT_MANIFEST.exists():
        raise FileNotFoundError(
            f"Processed manifest not found: {INPUT_MANIFEST}"
        )

    manifest = pd.read_csv(INPUT_MANIFEST)

    required_columns = {
        "processed_path",
        "actor_id",
        "filename",
    }

    missing_columns = required_columns - set(manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Manifest is missing required columns: {sorted(missing_columns)}"
        )

    if manifest.empty:
        raise ValueError("Processed manifest contains no recordings.")

    results = []
    errors = []

    total = len(manifest)

    for index, row in manifest.iterrows():
        file_name = row["filename"]

        try:
            result = extract_features_for_recording(row)

            results.append({
                **row.to_dict(),
                **result,
            })

        except Exception as exc:
            error = {
                "file_name": file_name,
                "processed_path": row["processed_path"],
                "error": str(exc),
            }

            errors.append(error)

            results.append({
                **row.to_dict(),
                "feature_path": None,
                "mfcc_frames": None,
                "log_mel_frames": None,
                "statistical_feature_count": None,
                "feature_status": "failed",
                "feature_error": str(exc),
            })

        completed = index + 1

        if completed % 100 == 0 or completed == total:
            print(f"Processed {completed}/{total} recordings")

    FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_MANIFEST, index=False)

    errors_df = pd.DataFrame(
        errors,
        columns=["file_name", "processed_path", "error"],
    )
    errors_df.to_csv(ERROR_REPORT, index=False)

    successful = len(results) - len(errors)

    print("\nFeature extraction summary")
    print("--------------------------")
    print(f"Total recordings: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(errors)}")
    print(f"Feature manifest: {OUTPUT_MANIFEST}")
    print(f"Error report: {ERROR_REPORT}")

    if errors:
        print("\nSome recordings failed. Check the error report.")
    else:
        print("\nAll feature extraction tasks completed successfully.")


if __name__ == "__main__":
    main()
