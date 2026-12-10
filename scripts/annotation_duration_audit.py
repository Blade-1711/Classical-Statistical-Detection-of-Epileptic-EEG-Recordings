
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "results" / "annotations_all.csv"
OUTPUT_DIR = PROJECT_DIR / "results"

df = pd.read_csv(INPUT_FILE)

# Treat missing durations as zero for this summary
df["duration_s"] = pd.to_numeric(
    df["duration_s"], errors="coerce"
).fillna(0)

# Summarize each exact annotation label
summary = (
    df.groupby("label")
    .agg(
        total_events=("label", "size"),
        files=("file", "nunique"),
        healthy_events=("group", lambda x: (x == "healthy").sum()),
        epileptic_events=("group", lambda x: (x == "epileptic").sum()),
        total_duration_s=("duration_s", "sum"),
        median_duration_s=("duration_s", "median"),
        zero_duration_events=("duration_s", lambda x: (x == 0).sum())
    )
    .reset_index()
)

summary["total_duration_min"] = (
    summary["total_duration_s"] / 60
)

summary = summary.sort_values(
    "files", ascending=False
)

summary.to_csv(
    OUTPUT_DIR / "annotation_duration_summary.csv",
    index=False
)

print("\n========== ANNOTATION DURATION AUDIT ==========")

print("\nTop 40 labels by number of files:")
print(
    summary.head(40)[
        [
            "label",
            "total_events",
            "files",
            "total_duration_min",
            "median_duration_s",
            "zero_duration_events"
        ]
    ].to_string(index=False)
)

print("\n========== SELECTED ANNOTATION LABELS ==========")

keywords = [
    "eyes",
    "hyperventilation",
    "photic",
    "movement",
    "blink",
    "seizure",
    "spike",
    "artifact",
    "sleep",
    "drows"
]

selected = summary[
    summary["label"].str.lower().apply(
        lambda label: any(word in label for word in keywords)
    )
]

print(
    selected[
        [
            "label",
            "total_events",
            "files",
            "healthy_events",
            "epileptic_events",
            "total_duration_min",
            "median_duration_s",
            "zero_duration_events"
        ]
    ].to_string(index=False)
)

print(
    "\nSaved:",
    OUTPUT_DIR / "annotation_duration_summary.csv"
)
