from compression.zstd import train_dict
from pathlib import Path
import argparse
import pandas as pd
import soundfile as sf

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

def assign_split(actor_id: int) -> str:
    """Assign speakers without allowing speaker leakage."""
    if 1 <= actor_id <= 16:
        return "train"
    if 17 <= actor_id <= 20:
        return "validation"
    if 21 <= actor_id <= 24:
        return "test"
    raise ValueError(f"Invalid actor id: {actor_id}")

def parse_filename(path: Path, project_root: Path) -> dict:
    """Extract metadata from a RAVDESS filename."""

    parts = path.stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Invalid RAVDESS filename: {path.name}")

    modality, channel, emotion, intensity, statement, repetition, actor = parts

    #audio only speech recordings only
    if modality != "03" or channel != "01":
        raise ValueError(f"Unexpected recording type: {path.name}")
    if emotion not in EMOTION_MAP:
        raise ValueError(f"Unexpected emotion: {path.name}")
    actor_id = int(actor)

    #odd actor IDs are male; even IDs are female
    gender = "male" if actor_id %2 else "female"
    audio_info = sf.info(str(path))

    if audio_info.frames <= 0:
        raise ValueError(f"Empty audio file: {path.name}")
    if audio_info.samplerate <= 0:
        raise ValueError(f"Invalid sampling rate: {path.name}")

    return {
        "filename": path.name,
        "relative_path": str(path.relative_to(project_root)),
        "emotion_id": emotion,
        "emotion": EMOTION_MAP[emotion],
        "intensity_id": intensity,
        "statement_id": statement,
        "repetition_id": repetition,
        "actor_id": actor_id,
        "speaker_gender": gender,
        "split": assign_split(actor_id),
        "sample_rate": audio_info.samplerate,
        "channles": audio_info.channels,
        "duration_seconds": audio_info.duration,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        default="data/raw/ravdess_speech",
        help="Path to RAVDESS speech dataset",
    )
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[2]

    data_dir = project_root / args.data_dir
    output_dir = project_root / "data/metadata"

    output_dir.mkdir(parents=True, exist_ok=True)
    if not data_dir.exists():
        raise ValueError(f"Dataset directory not found: {data_dir}")

    audio_files = sorted(data_dir.rglob("*.wav"))

    if not audio_files:
        raise RuntimeError("No WAV files found")
    records = []

    for path in audio_files:
        try:
            records.append(parse_filename(path, project_root))
        except Exception as exc:
            raise RuntimeError(f"Failed to process {path.name}: {exc}") from exc


    manifest = pd.DataFrame(records)

    manifest_path = output_dir / "ravdess_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print("\nDataset ingestion completed")
    print(f"Total recordings: {len(manifest)}")
    print(f"unique speakers: {manifest['actor_id'].nunique()}")
    print("\nEmtion distribution:")
    print(manifest["emotion"].value_counts().sort_index())
    print("\nSplit distribution:")
    print(manifest["split"].value_counts())
    print("\nSample rates:")
    print(manifest["sample_rate"].value_counts())
    print(f"\nManifest saved to: {manifest_path}")

if __name__ == "__main__":
    main()