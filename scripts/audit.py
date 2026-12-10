"""
Step 1 - Data audit: read the header of every EDF file (no signal loading, so it is fast)
and save one summary row per file to audit.csv. No patient names are written out.

Run:  python audit_edf.py
"""
from pathlib import Path
import mne
import pandas as pd

mne.set_log_level("ERROR")

# >>> Folder that contains the 'epileptic' and 'healthy' subfolders <<<
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_DIR as DATA_DIR

# The 19 standard 10-20 scalp electrodes we will analyse
STANDARD_19 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
               "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
# Newer naming for the same electrodes (T7=T3, T8=T4, P7=T5, P8=T6)
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}


def clean_name(ch):
    """'EEG Fp1-REF' -> 'Fp1'"""
    name = ch.replace("EEG", "").replace("-REF", "").replace("-Ref", "").strip()
    return ALIASES.get(name, name)


rows = []
files = sorted(DATA_DIR.rglob("*.edf"))
print(f"Found {len(files)} EDF files\n")

for i, f in enumerate(files, 1):
    group = f.parent.name  # 'epileptic' or 'healthy'
    row = {"group": group, "file": f.name}
    try:
        raw = mne.io.read_raw_edf(f, preload=False)
        names = [clean_name(c) for c in raw.ch_names]
        missing = [c for c in STANDARD_19 if c not in names]
        ann = raw.annotations
        row.update({
            "sfreq": raw.info["sfreq"],
            "n_channels": len(raw.ch_names),
            "duration_min": round(raw.times[-1] / 60, 1),
            "has_ecg": any("ECG" in c or "EKG" in c for c in raw.ch_names),
            "n_missing_std19": len(missing),
            "missing_std19": " ".join(missing),
            "n_annotations": len(ann),
            "annotation_types": " | ".join(sorted(set(ann.description))[:15]),
            "error": "",
        })
    except Exception as e:
        row["error"] = str(e)[:200]
    rows.append(row)
    print(f"[{i}/{len(files)}] {group}/{f.name}  "
          f"{row.get('sfreq', '?')} Hz, {row.get('duration_min', '?')} min"
          f"{'  ERROR' if row['error'] else ''}")

df = pd.DataFrame(rows)
df.to_csv("audit.csv", index=False)

# ---------- Summary ----------
print("\n================ SUMMARY ================")
print("\nFiles per group:\n", df.group.value_counts().to_string())
print("\nSampling rates (Hz) per group:\n", pd.crosstab(df.group, df.sfreq).to_string())
print("\nDuration (minutes) per group:\n",
      df.groupby("group").duration_min.describe().round(1).to_string())
print("\nFiles missing any of the 19 standard electrodes:",
      (df.n_missing_std19 > 0).sum())
print("Files with an ECG channel:", df.has_ecg.sum(), "of", len(df))
print("Files with annotations:", (df.n_annotations > 0).sum())
print("Files that failed to open:", (df.error != "").sum())
print("Files shorter than 10 minutes:", (df.duration_min < 10).sum())
print("\nFull details saved to audit.csv")
