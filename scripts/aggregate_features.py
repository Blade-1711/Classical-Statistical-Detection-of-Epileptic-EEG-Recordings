"""Corrected EEG recording-level aggregation. Run from project root: python -m scripts.aggregate_features"""
from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
INPUT_ROOT = ROOT / "derived" / "epoch_features"
OUTPUT_ROOT = ROOT / "derived" / "recording_features"
RESULTS_ROOT = ROOT / "results"
GROUPS = ["healthy", "epileptic"]
FEATURES = [
    "mean_uV", "variance_uV2", "std_uV", "rms_uV", "skewness", "excess_kurtosis",
    "peak_to_peak_uV", "line_length_uV", "hjorth_mobility", "hjorth_complexity",
    "total_power_0p5_40_uV2", "delta_power_uV2", "delta_relative_power",
    "theta_power_uV2", "theta_relative_power", "alpha_power_uV2", "alpha_relative_power",
    "beta_power_uV2", "beta_relative_power", "spectral_entropy",
]
CHANNELS_EXPECTED = 19
STATS = {
    "mean": lambda x: x.mean(),
    "std": lambda x: x.std(ddof=1),
    "median": lambda x: x.median(),
    "iqr": lambda x: x.quantile(.75) - x.quantile(.25),
    "q90": lambda x: x.quantile(.90),
    "q95": lambda x: x.quantile(.95),
    "min": lambda x: x.min(),
    "max": lambda x: x.max(),
}

def aggregate_file(src: Path, group: str) -> pd.DataFrame:
    df = pd.read_csv(src, compression="gzip")
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    for col in ["channel", "recording_id"]:
        if col not in df.columns:
            raise ValueError(f"Missing metadata column: {col}")
    rec_ids = df.recording_id.dropna().unique()
    if len(rec_ids) != 1:
        raise ValueError(f"Expected one recording_id; found {len(rec_ids)}")
    if "group" in df.columns:
        found_groups = df.group.dropna().unique()
        if len(found_groups) and (len(found_groups) != 1 or found_groups[0] != group):
            raise ValueError(f"Group mismatch: {found_groups} vs {group}")
    channels = sorted(df.channel.dropna().unique())
    if len(channels) != CHANNELS_EXPECTED:
        raise ValueError(f"Expected 19 channels, found {len(channels)}")
    if {"epoch_index", "channel"}.issubset(df.columns) and df.duplicated(["epoch_index", "channel"]).any():
        raise ValueError("Duplicate epoch/channel rows detected")
    rec_id = str(rec_ids[0])
    rows = []
    for ch in channels:
        sub = df.loc[df.channel == ch]
        for feature in FEATURES:
            vals = pd.to_numeric(sub[feature], errors="coerce").dropna()
            if vals.empty:
                raise ValueError(f"No values for {ch}/{feature}")
            row = {"group": group, "recording_id": rec_id, "channel": ch, "feature": feature, "n_epochs": int(len(vals))}
            for stat, fn in STATS.items():
                row[stat] = fn(vals)
            rows.append(row)
    result = pd.DataFrame(rows)
    expected = CHANNELS_EXPECTED * len(FEATURES)
    if len(result) != expected:
        raise ValueError(f"Expected {expected} output rows, got {len(result)}")
    return result

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    logs, parts, success, failed, skipped = [], [], 0, 0, 0
    expected_per_recording = CHANNELS_EXPECTED * len(FEATURES)
    for group in GROUPS:
        in_dir, out_dir = INPUT_ROOT / group, OUTPUT_ROOT / group
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(in_dir.glob("*_features.csv.gz"))
        for src in files:
            out_file = out_dir / (src.stem.replace("_features", "") + "_recording_features.csv.gz")
            try:
                # Always rebuild: prior output used an erroneous 22-feature selection.
                agg = aggregate_file(src, group)
                agg.to_csv(out_file, index=False, compression="gzip")
                parts.append(agg); success += 1
                logs.append({"group": group, "file": src.name, "status": "SUCCESS", "rows": len(agg), "error": ""})
                print(f"[{group}] {src.name} -> {len(agg)} rows")
            except Exception as e:
                failed += 1
                logs.append({"group": group, "file": src.name, "status": "FAILED", "rows": 0, "error": repr(e)})
                print(f"[FAILED] {group}/{src.name}: {e}")
    summary = ["Recording-Level Feature Aggregation Summary", "=" * 44,
               f"Explicit feature count: {len(FEATURES)}", f"Statistics per feature: {len(STATS)}",
               f"Expected feature rows per recording: {expected_per_recording}", f"Successful: {success}", f"Failed: {failed}"]
    if parts:
        combined = pd.concat(parts, ignore_index=True)
        combined_path = OUTPUT_ROOT / "recording_features_all.csv.gz"
        combined.to_csv(combined_path, index=False, compression="gzip")
        keys = ["group", "recording_id", "channel", "feature"]
        per_rec = combined.groupby(["group", "recording_id"]).size()
        expected_total = 199 * expected_per_recording
        summary += [f"Combined rows: {len(combined)}", f"Expected rows for 199 recordings: {expected_total}",
                    f"Unique recordings: {combined.recording_id.nunique()}", f"Unique channels: {combined.channel.nunique()}",
                    f"Unique features: {combined.feature.nunique()}", 
                    f"Duplicate aggregation keys: {int(combined.duplicated(keys).sum())}",
                    f"Recordings with unexpected row counts: {int((per_rec != expected_per_recording).sum())}",
                    f"Combined output: {combined_path}"]
        if len(combined) != expected_total:
            summary.append("WARNING: row total differs from 199-recording expectation; check input file count.")
    else:
        summary.append("No successful aggregations produced.")
    summary_path = RESULTS_ROOT / "recording_feature_aggregation_summary.txt"
    log_path = RESULTS_ROOT / "recording_feature_aggregation_log.csv"
    summary_path.write_text("\n".join(summary), encoding="utf-8")
    pd.DataFrame(logs).to_csv(log_path, index=False)
    print("\nAggregation complete.")
    print(f"Summary: {summary_path}")
    print(f"Log: {log_path}")
    if parts: print(f"Combined rows: {len(combined)}")

if __name__ == "__main__":
    main()
