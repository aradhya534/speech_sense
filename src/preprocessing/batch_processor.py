
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src.preprocessing.audio_processor import (
    preprocess_audio,
    save_processed_audio,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "ravdess_manifest.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT / "data" / "processed" / "ravdess_speech"
)

METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

PROCESSED_MANIFEST_PATH = (
    METADATA_DIR / "processed_manifest.csv"
)

ERROR_REPORT_PATH = (
    METADATA_DIR / "processing_errors.csv"
)


def process_dataset():
    manifest = pd.read_csv(MANIFEST_PATH)

    successful_records = []
    failed_records = []

    print(f"Total recordings to process: {len(manifest)}")

    for _, row in tqdm(
        manifest.iterrows(),
        total=len(manifest),
        desc="Processing audio",
    ):
        file_name = row["filename"]
        relative_path = Path(row["relative_path"])

        source_path = PROJECT_ROOT / relative_path

        actor_folder = source_path.parent.name

        output_path = OUTPUT_ROOT / actor_folder / file_name

        try:
            audio, sample_rate = preprocess_audio(source_path)

            save_processed_audio(
                audio,
                sample_rate,
                output_path,
            )

            successful_records.append({
                **row.to_dict(),
                "processed_path": str(
                    output_path.relative_to(PROJECT_ROOT)
                ),
                "processed_sample_rate": sample_rate,
                "processed_duration_seconds": len(audio) / sample_rate,
                "processing_status": "success",
            })

        except Exception as error:
            failed_records.append({
                "filename": file_name,
                "source_path": str(relative_path),
                "error": str(error),
            })

    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    successful_df = pd.DataFrame(successful_records)
    failed_df = pd.DataFrame(failed_records)

    successful_df.to_csv(
        PROCESSED_MANIFEST_PATH,
        index=False,
    )

    failed_df.to_csv(
        ERROR_REPORT_PATH,
        index=False,
    )

    print("\n" + "=" * 50)
    print("BATCH PROCESSING SUMMARY")
    print("=" * 50)

    print(f"Total recordings: {len(manifest)}")
    print(f"Successful: {len(successful_df)}")
    print(f"Failed: {len(failed_df)}")

    if not successful_df.empty:
        print(
            "\nProcessed sample rates:\n",
            successful_df["processed_sample_rate"].value_counts(),
        )

    print("\nProcessed manifest:", PROCESSED_MANIFEST_PATH)
    print("Error report:", ERROR_REPORT_PATH)


if __name__ == "__main__":
    process_dataset()
