
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "processed_manifest.csv"
)

REPORT_PATH = (
    PROJECT_ROOT / "data" / "metadata" / "audio_quality_report.csv"
)

EXPECTED_SAMPLE_RATE = 16000


def inspect_audio(row):
    file_path = PROJECT_ROOT / row["processed_path"]

    result = {
        "file_name": row["filename"],
        "processed_path": row["processed_path"],
        "exists": file_path.exists(),
        "valid": False,
        "sample_rate": None,
        "channels": None,
        "duration_seconds": None,
        "duration_difference_seconds": None,
        "peak_amplitude": None,
        "rms_amplitude": None,
        "zero_sample_ratio": None,
        "clipped_sample_ratio": None,
        "error": None,
    }

    try:
        if not file_path.exists():
            raise FileNotFoundError(file_path)

        audio, sample_rate = sf.read(
            file_path,
            dtype="float32",
            always_2d=True,
        )

        if audio.size == 0:
            raise ValueError("Empty audio file")

        if not np.isfinite(audio).all():
            raise ValueError("Non-finite audio samples")

        channels = audio.shape[1]
        duration = len(audio) / sample_rate

        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))

        zero_ratio = float(np.mean(audio == 0))
        clipped_ratio = float(np.mean(np.abs(audio) >= 0.999))

        original_duration = float(row["duration_seconds"])
        duration_difference = abs(duration - original_duration)

        result.update({
            "valid": True,
            "sample_rate": sample_rate,
            "channels": channels,
            "duration_seconds": duration,
            "duration_difference_seconds": duration_difference,
            "peak_amplitude": peak,
            "rms_amplitude": rms,
            "zero_sample_ratio": zero_ratio,
            "clipped_sample_ratio": clipped_ratio,
        })

    except Exception as error:
        result["error"] = str(error)

    return result


def main():
    manifest = pd.read_csv(MANIFEST_PATH)

    print(f"Inspecting {len(manifest)} processed recordings...\n")

    results = []

    for _, row in manifest.iterrows():
        results.append(inspect_audio(row))

    report = pd.DataFrame(results)

    report.to_csv(REPORT_PATH, index=False)

    valid = report["valid"]

    checks = {
        "Files exist": report["exists"].all(),
        "All audio decodes": valid.all(),
        "All sample rates are 16 kHz": (
            report.loc[valid, "sample_rate"]
            .eq(EXPECTED_SAMPLE_RATE).all()
        ),
        "All files are mono": (
            report.loc[valid, "channels"].eq(1).all()
        ),
        "No completely silent files": (
            report.loc[valid, "rms_amplitude"].gt(0).all()
        ),
        "Duration preserved": (
            report.loc[valid, "duration_difference_seconds"]
            .le(2 / EXPECTED_SAMPLE_RATE).all()
        ),
    }

    print("=" * 55)
    print("AUDIO QUALITY VALIDATION")
    print("=" * 55)

    print(f"\nTotal files: {len(report)}")
    print(f"Valid files: {valid.sum()}")
    print(f"Invalid files: {(~valid).sum()}")

    print("\nValidation checks:")

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")

    if valid.any():
        valid_report = report.loc[valid]

        print("\nAudio statistics:")
        print(
            "Duration range:",
            round(valid_report["duration_seconds"].min(), 3),
            "-",
            round(valid_report["duration_seconds"].max(), 3),
            "seconds",
        )
        print(
            "Peak amplitude range:",
            round(valid_report["peak_amplitude"].min(), 4),
            "-",
            round(valid_report["peak_amplitude"].max(), 4),
        )
        print(
            "RMS amplitude range:",
            round(valid_report["rms_amplitude"].min(), 4),
            "-",
            round(valid_report["rms_amplitude"].max(), 4),
        )
        print(
            "Maximum clipped-sample ratio:",
            round(valid_report["clipped_sample_ratio"].max(), 6),
        )

    print(f"\nDetailed report saved to:\n{REPORT_PATH}")

    if not all(checks.values()):
        print("\nSome validation checks failed. Inspect the report.")
    else:
        print("\nAll audio quality checks passed!")


if __name__ == "__main__":
    main()
