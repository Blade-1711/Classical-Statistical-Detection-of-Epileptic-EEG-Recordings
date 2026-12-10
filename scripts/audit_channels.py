import sys
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from config import RAW_DIR, GROUPS, load_19_channels

records = []

for group in GROUPS:

    group_dir = RAW_DIR / group
    edf_files = sorted(group_dir.rglob("*.edf"))

    print(f"\nAuditing {group}: {len(edf_files)} EDF files")

    for i, filepath in enumerate(edf_files, start=1):

        try:
            raw = load_19_channels(filepath, preload=False)

            records.append({
                "group": group,
                "file": filepath.name,
                "status": "OK",
                "sampling_rate": raw.info["sfreq"],
                "duration_s": round(raw.times[-1], 2),
                "channels": len(raw.ch_names),
                "missing_channels": ""
            })

        except Exception as error:

            records.append({
                "group": group,
                "file": filepath.name,
                "status": "FAILED",
                "sampling_rate": None,
                "duration_s": None,
                "channels": None,
                "missing_channels": str(error)
            })

        if i % 10 == 0:
            print(f"  Checked {i}/{len(edf_files)}")

df = pd.DataFrame(records)

output_file = PROJECT_DIR / "results" / "channel_audit.csv"
df.to_csv(output_file, index=False)

print("\n========== AUDIT SUMMARY ==========")

print(df.groupby(["group", "status"]).size())

print("\nSampling-rate distribution:")
print(df[df["status"] == "OK"].groupby(
    ["group", "sampling_rate"]
).size())

print("\nFailed recordings:")
print(df[df["status"] == "FAILED"][["group", "file", "missing_channels"]])

print("\nAudit saved to:", output_file)