
import sys
from pathlib import Path
from collections import Counter, defaultdict

import mne
import pandas as pd

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config import RAW_DIR, GROUPS, REPORT_DIR

# ============================================================
# 2. INITIALIZE COUNTERS
# ============================================================

label_counts = {g: Counter() for g in GROUPS}
file_counts = {g: Counter() for g in GROUPS}

no_annotations = defaultdict(list)
failed = []
rows = []

# ============================================================
# 3. READ ANNOTATIONS FROM ALL EDF FILES
# ============================================================

for group in GROUPS:

    files = sorted((RAW_DIR / group).rglob("*.edf"))

    print(f"\n{group}: {len(files)} files found")

    for i, filepath in enumerate(files, start=1):

        print(f"  [{i}/{len(files)}] Processing...", end="\r")

        try:
            raw = mne.io.read_raw_edf(
                filepath,
                preload=False,
                verbose="ERROR"
            )

            annotations = raw.annotations

            labels = [
                description.strip()
                for description in annotations.description
            ]

            if not labels:
                no_annotations[group].append(filepath.name)

            label_counts[group].update(labels)
            file_counts[group].update(set(labels))

            for label, onset, duration in zip(
                labels,
                annotations.onset,
                annotations.duration
            ):

                rows.append({
                    "group": group,
                    "file": filepath.name,
                    "label": label,
                    "onset_s": round(float(onset), 2),
                    "duration_s": round(float(duration), 2)
                })

        except Exception as error:

            failed.append({
                "group": group,
                "file": filepath.name,
                "error": str(error)
            })

    print(f"\nCompleted {group}")

# ============================================================
# 4. CREATE ANNOTATION SUMMARY
# ============================================================

all_labels = sorted(
    set(label_counts["healthy"]) |
    set(label_counts["epileptic"])
)

summary = pd.DataFrame({

    "label": all_labels,

    "healthy_files": [
        file_counts["healthy"][label]
        for label in all_labels
    ],

    "epileptic_files": [
        file_counts["epileptic"][label]
        for label in all_labels
    ],

    "healthy_total": [
        label_counts["healthy"][label]
        for label in all_labels
    ],

    "epileptic_total": [
        label_counts["epileptic"][label]
        for label in all_labels
    ]

})

summary = summary.sort_values(
    ["healthy_files", "epileptic_files"],
    ascending=False
)

# ============================================================
# 5. DISPLAY SUMMARY
# ============================================================

print("\n========== ANNOTATION SUMMARY ==========")

print("Number of unique annotation labels:", len(all_labels))

print("\nTop 30 annotation labels:")

print(
    summary.head(30).to_string(index=False)
)

print("\n========== FILES WITHOUT ANNOTATIONS ==========")

for group in GROUPS:
    print(
        f"{group}: {len(no_annotations[group])}"
    )

print("\n========== FAILED FILES ==========")

print("Total failed:", len(failed))

# ============================================================
# 6. SAVE RESULTS
# ============================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

pd.DataFrame(rows).to_csv(
    REPORT_DIR / "annotations_all.csv",
    index=False
)

summary.to_csv(
    REPORT_DIR / "annotation_summary.csv",
    index=False
)

pd.DataFrame(failed).to_csv(
    REPORT_DIR / "annotation_failed_files.csv",
    index=False
)

print("\nAnnotation audit completed.")

print("Results saved in:", REPORT_DIR)
