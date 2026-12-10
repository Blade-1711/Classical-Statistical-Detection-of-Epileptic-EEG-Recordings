
import pandas as pd
from pathlib import Path
import re

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "results" / "annotations_all.csv"
OUTPUT_DIR = PROJECT_DIR / "results"

df = pd.read_csv(INPUT_FILE)

# Convert numerical columns
df["onset_s"] = pd.to_numeric(df["onset_s"], errors="coerce")
df["duration_s"] = pd.to_numeric(df["duration_s"], errors="coerce").fillna(0)

# Relevant annotation categories
def is_relevant(label):
    label = str(label).lower()

    keywords = [
        "eyes closed", "eyes open",
        "hyperventilation", "movement",
        "sleep", "drowsy", "seizure",
        "artifact", "blink", "photo",
        "photic"
    ]

    frequency_label = re.search(r"\b\d+\s*hz\b", label)

    return (
        any(word in label for word in keywords)
        or frequency_label is not None
    )

df["relevant"] = df["label"].apply(is_relevant)

# Select one representative recording from each group.
# Choose the recording with the largest number of relevant annotations.
selected_files = []

for group in ["healthy", "epileptic"]:

    group_df = df[
        (df["group"] == group) & df["relevant"]
    ]

    counts = (
        group_df.groupby("file")
        .size()
        .sort_values(ascending=False)
    )

    if len(counts) == 0:
        continue

    selected_file = counts.index[0]
    selected_files.append(selected_file)

    print("\n" + "=" * 75)
    print(f"GROUP: {group}")
    print(f"Selected recording: {selected_file}")
    print(f"Relevant annotations: {counts.iloc[0]}")
    print("=" * 75)

    timeline = (
        df[df["file"] == selected_file]
        .sort_values("onset_s")
    )

    print(
        timeline[
            ["onset_s", "duration_s", "label"]
        ].to_string(index=False)
    )

# Save selected timelines
if selected_files:
    result = df[df["file"].isin(selected_files)].copy()
    result = result.sort_values(["group", "file", "onset_s"])

    result.to_csv(
        OUTPUT_DIR / "annotation_timeline_examples.csv",
        index=False
    )

    print("\nSaved annotation_timeline_examples.csv")
