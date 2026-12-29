from pathlib import Path
import random
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data" / "metadata" / "ravdess_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "metadata"

EMOTION_COLUMN = "emotion"
ACTOR_COLUMN = "actor_id"

def create_speaker_independent_split(df):
    """create a gender balanced split with no speaker overlap"""

    rng = random.Random(RANDOM_STATE)
    male_actors = sorted(
        actor for actor in df[ACTOR_COLUMN].unique() if actor %2
    )
    female_actors = sorted(
        actor for actor in df[ACTOR_COLUMN].unique() if not actor %2
    )
    rng.shuffle(male_actors)
    rng.shuffle(female_actors)

    #8 male-coded + 8 female-coded actors for training
    #2 + 2 for validation
    #2 + 2 for testing

    train_actors = male_actors[:8] + female_actors[:8]
    val_actors = male_actors[8:10] + female_actors[8:10]
    test_actors = male_actors[10:12] + female_actors[10:12]

    split_df = df.copy()

    split_df["split"] = None
    split_df.loc[
        split_df[ACTOR_COLUMN].isin(train_actors), "split"
    ] = "train"
    split_df.loc[
        split_df[ACTOR_COLUMN].isin(val_actors), "split"
    ] = "validation"
    split_df.loc[
        split_df[ACTOR_COLUMN].isin(test_actors), "split"
    ] = "test"

    # verify that no speaker overlap
    train_set = set(train_actors)
    val_set = set(val_actors)
    test_set = set(test_actors)

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    assert len(train_set) == 16
    assert len(val_set) == 4
    assert len(test_set) == 4

    return split_df

def create_random_split(df):
    """create a stratified recording-level 80/10/10"""

    train_df, remaining_df = train_test_split(
        df,
        test_size=0.2,
        stratify=df[EMOTION_COLUMN],
        random_state=RANDOM_STATE,
    )

    val_df, test_df = train_test_split(
        remaining_df,
        test_size=0.5,
        stratify=remaining_df[EMOTION_COLUMN],
        random_state=RANDOM_STATE,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"


    return pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True,
    )

def print_split_summary(df, title):
    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)

    print("\nRecording counts:")
    print(df["split"].value_counts())

    print("\nEmotion distribution:")
    print(
        pd.crosstab(
            df["split"],
            df[EMOTION_COLUMN],
        )
    )
    print("\nUnique actors per split:")
    print(
        df.groupby("split")[ACTOR_COLUMN].nunique()
    )

def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest file not found at {MANIFEST_PATH}"
        )

    df = pd.read_csv(MANIFEST_PATH)

    required_columns = {ACTOR_COLUMN, EMOTION_COLUMN}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 1440 or df[ACTOR_COLUMN].nunique() != 24:
        raise ValueError(
            "Unexpected dataset size or number of actors"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    #primary experiment: unseen speakers
    speaker_split = create_speaker_independent_split(df)
    speaker_path = OUTPUT_DIR / "speaker_independent_split.csv"
    speaker_split.to_csv(speaker_path, index=False)

    print_split_summary(
        speaker_split,
        "Speaker independent split",
    )

    # secondary experiment: random recording-level split

    random_split = create_random_split(df)

    random_path = OUTPUT_DIR / "random_split.csv"
    random_split.to_csv(random_path, index=False)
    print_split_summary(random_split, "Random stratified split")

    print("\nsaved files:")
    print(speaker_path)
    print(random_path)

    print("\nboth splits generated successfully")

if __name__ == "__main__":
    main()
