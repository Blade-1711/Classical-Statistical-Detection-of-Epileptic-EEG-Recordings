
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "results" / "annotations_all.csv"
OUTPUT_DIR = PROJECT_DIR / "results"

df = pd.read_csv(INPUT_FILE)

df["onset_s"] = pd.to_numeric(df["onset_s"], errors="coerce")

# Normalize labels for comparison
df["label_clean"] = (
    df["label"]
    .astype(str)
    .str.strip()
    .str.lower()
)

eye_labels = ["eyes open", "eyes closed"]

eye_df = df[df["label_clean"].isin(eye_labels)].copy()

results = []

for (group, filename), recording in eye_df.groupby(["group", "file"]):

    recording = recording.sort_values("onset_s")

    labels = recording["label_clean"].tolist()

    has_open = "eyes open" in labels
    has_closed = "eyes closed" in labels

    transitions = sum(
        labels[i] != labels[i - 1]
        for i in range(1, len(labels))
    )

    results.append({
        "group": group,
        "file": filename,
        "eye_events": len(labels),
        "has_open": has_open,
        "has_closed": has_closed,
        "alternations": transitions,
        "first_event_s": recording["onset_s"].iloc[0],
        "last_event_s": recording["onset_s"].iloc[-1]
    })

result = pd.DataFrame(results)

result.to_csv(
    OUTPUT_DIR / "annotation_state_audit.csv",
    index=False
)

print("\n========== EYE-STATE AUDIT ==========")

if len(result):
    print("\nRecordings with eye-state annotations:")
    print(result.groupby("group").agg(
        recordings=("file", "nunique"),
        both_states=("has_open", lambda x: x.sum()),
        mean_events=("eye_events", "mean"),
        mean_alternations=("alternations", "mean")
    ))

    print("\nRecordings with both states:")

    result["both_states"] = (
        result["has_open"] & result["has_closed"]
    )

    print(
        result.groupby("group")["both_states"]
        .agg(
            total_recordings="count",
            recordings_with_both="sum"
        )
    )

    print("\nEye-state annotation coverage:")

    print(
        result.groupby("group")["both_states"]
        .mean() * 100
    )

else:
    print("No eye-state annotations found.")

print("\nSaved annotation_state_audit.csv")
