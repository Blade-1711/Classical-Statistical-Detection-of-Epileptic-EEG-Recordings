"""
EEG extreme-value investigation.

Purpose:
  1. Find unusually large feature values within each recording and channel.
  2. List the most extreme observations across the full dataset.
  3. Preserve the original epoch index and channel so the corresponding EEG
     waveform can be inspected later.

This script DOES NOT delete, clip, normalize, or modify any feature/EEG data.

Run from the project root:
    python scripts\\investigate_extremes.py

Input:
    derived\\epoch_features\\healthy\\*_features.csv.gz
    derived\\epoch_features\\epileptic\\*_features.csv.gz

Output:
    results\\extreme_value_candidates.csv
    results\\extreme_value_top_observations.csv
    results\\extreme_value_recording_summary.csv
    results\\extreme_value_investigation_summary.txt
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from config import PROJECT_DIR, REPORT_DIR, GROUPS

FEATURE_DIR = PROJECT_DIR / "derived" / "epoch_features"

# These features are useful for identifying unusually large-amplitude
# observations. Power and amplitude features are positive-valued.
FEATURES_TO_INVESTIGATE = [
    "rms_uV",
    "peak_to_peak_uV",
    "variance_uV2",
    "line_length_uV",
    "delta_power_uV2",
    "total_power_0p5_40_uV2",
]

# Robust-z threshold. This is a screening threshold, not a clinical cutoff.
ROBUST_Z_THRESHOLD = 6.0

# Keep this many largest observations per group and feature.
TOP_N_PER_GROUP_FEATURE = 20

# Limit candidate rows in the main output per recording/channel/feature.
# All observations above the robust-z threshold are retained; this setting
# only limits the additional "top observation" report.
VERBOSE = True


def robust_z_scores(values):
    """
    Compute robust z-scores using median and MAD.

    For positive features, values are transformed with log10(value + epsilon)
    before calculating robust scores. This reduces the influence of the
    strongly right-skewed distributions commonly seen in power/amplitude data.

    robust_z = 0.67448975 * (x - median) / MAD

    If MAD is zero, use IQR / 1.349 as a fallback scale.
    """
    x = np.asarray(values, dtype=float)
    result = np.full(x.shape, np.nan, dtype=float)
    finite = np.isfinite(x)

    if finite.sum() == 0:
        return result

    xf = x[finite]

    # All selected features should be nonnegative except for possible
    # tiny numerical deviations. Use log transform for nonnegative data.
    if np.nanmin(xf) >= 0:
        positive = xf[xf > 0]
        epsilon = max(np.finfo(float).tiny, np.median(positive) * 1e-12) if positive.size else 1e-12
        transformed = np.log10(xf + epsilon)
    else:
        transformed = xf

    med = np.median(transformed)
    mad = np.median(np.abs(transformed - med))

    if mad > 0:
        scale = mad
    else:
        q25, q75 = np.percentile(transformed, [25, 75])
        iqr = q75 - q25
        scale = iqr / 1.349 if iqr > 0 else 0.0

    if scale == 0:
        # If the distribution is almost entirely constant, only values
        # different from the median can be screened as unusual.
        deviations = np.abs(transformed - med)
        nonzero = deviations[deviations > 0]
        if nonzero.size:
            scale = np.median(nonzero)
        else:
            result[finite] = 0.0
            return result

    result[finite] = 0.67448975 * (transformed - med) / scale
    return result


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    candidate_frames = []
    top_frames = []
    recording_rows = []
    files_found = 0
    files_failed = []

    # Track top observations without retaining every row from every file.
    top_by_group_feature = {}

    for group in GROUPS:
        group_dir = FEATURE_DIR / group
        if not group_dir.exists():
            warnings.warn(f"Missing feature directory: {group_dir}")
            continue

        files = sorted(group_dir.glob("*_features.csv.gz"))
        files_found += len(files)

        for file_path in files:
            recording_id = file_path.name.replace("_features.csv.gz", "")

            try:
                df = pd.read_csv(file_path, compression="gzip")
            except Exception as exc:
                files_failed.append({
                    "group": group,
                    "recording_id": recording_id,
                    "error": repr(exc),
                })
                continue

            required = {"epoch_index", "channel"}
            if not required.issubset(df.columns):
                files_failed.append({
                    "group": group,
                    "recording_id": recording_id,
                    "error": f"Missing required columns: {required - set(df.columns)}",
                })
                continue

            available_features = [
                feature for feature in FEATURES_TO_INVESTIGATE
                if feature in df.columns
            ]

            if not available_features:
                files_failed.append({
                    "group": group,
                    "recording_id": recording_id,
                    "error": "None of the selected investigation features were found.",
                })
                continue

            df["group"] = group
            df["recording_id"] = recording_id

            recording_flag_counts = {}
            recording_max_z = 0.0
            recording_candidate_keys = set()

            # Calculate robust scores separately within each channel of
            # each recording. This detects unusual epochs relative to that
            # channel's own recording baseline.
            for feature in available_features:
                df[feature] = pd.to_numeric(df[feature], errors="coerce")
                z_col = f"{feature}_robust_z"
                df[z_col] = np.nan

                for channel, indices in df.groupby("channel").groups.items():
                    z = robust_z_scores(df.loc[indices, feature].to_numpy())
                    df.loc[indices, z_col] = z

                flagged = df[z_col] >= ROBUST_Z_THRESHOLD
                count = int(flagged.sum())
                recording_flag_counts[feature] = count

                if count:
                    recording_candidate_keys.update(df.index[flagged].tolist())

                finite_z = df[z_col].replace([np.inf, -np.inf], np.nan).dropna()
                if not finite_z.empty:
                    recording_max_z = max(recording_max_z, float(finite_z.max()))

                # Retain the largest values across the dataset, per group
                # and feature. This also finds recordings whose entire
                # distribution may be unusually high.
                top_key = (group, feature)
                subset = df[["group", "recording_id", "epoch_index", "channel", feature]].dropna()
                if not subset.empty:
                    current = top_by_group_feature.get(top_key)
                    combined = subset if current is None else pd.concat([current, subset], ignore_index=True)
                    top_by_group_feature[top_key] = (
                        combined.nlargest(TOP_N_PER_GROUP_FEATURE, feature)
                        .drop_duplicates(subset=["recording_id", "epoch_index", "channel"])
                        .reset_index(drop=True)
                    )

            # Keep all rows that crossed the within-recording robust-z limit.
            if recording_candidate_keys:
                selected = df.loc[sorted(recording_candidate_keys)].copy()
                selected["flagged_features"] = ""
                for idx in selected.index:
                    hits = [
                        feature for feature in available_features
                        if pd.notna(df.at[idx, f"{feature}_robust_z"])
                        and df.at[idx, f"{feature}_robust_z"] >= ROBUST_Z_THRESHOLD
                    ]
                    selected.at[idx, "flagged_features"] = ";".join(hits)

                candidate_cols = [
                    "group", "recording_id", "epoch_index", "channel",
                    "epoch_start_s", "epoch_end_s",
                    "flagged_features",
                ]
                for feature in available_features:
                    candidate_cols.extend([feature, f"{feature}_robust_z"])
                candidate_cols = [c for c in candidate_cols if c in selected.columns]
                candidate_frames.append(selected[candidate_cols])

            recording_rows.append({
                "group": group,
                "recording_id": recording_id,
                "n_rows": len(df),
                "n_epochs": int(df["epoch_index"].nunique()),
                "n_channels": int(df["channel"].nunique()),
                "n_candidate_epoch_channel_rows": len(recording_candidate_keys),
                "maximum_robust_z": recording_max_z,
                **{f"n_flagged_{k}": v for k, v in recording_flag_counts.items()},
            })

            if VERBOSE:
                print(
                    f"[OK] {group}/{recording_id}: "
                    f"{len(recording_candidate_keys)} candidate epoch-channel rows"
                )

    # Combine output tables.
    candidates = (
        pd.concat(candidate_frames, ignore_index=True)
        if candidate_frames else pd.DataFrame()
    )
    recording_summary = pd.DataFrame(recording_rows)

    top_rows = []
    for (group, feature), table in top_by_group_feature.items():
        table = table.copy()
        table["feature"] = feature
        table = table.rename(columns={feature: "feature_value"})
        top_rows.append(table)

    top_observations = (
        pd.concat(top_rows, ignore_index=True)
        if top_rows else pd.DataFrame()
    )

    # Sort candidates by strongest robust score.
    if not candidates.empty:
        z_columns = [c for c in candidates.columns if c.endswith("_robust_z")]
        candidates["maximum_robust_z"] = candidates[z_columns].max(axis=1)
        candidates = candidates.sort_values(
            "maximum_robust_z", ascending=False
        )

    if not top_observations.empty:
        top_observations = top_observations.sort_values(
            ["group", "feature", "feature_value"],
            ascending=[True, True, False],
        )

    # Save reports.
    candidate_path = REPORT_DIR / "extreme_value_candidates.csv"
    top_path = REPORT_DIR / "extreme_value_top_observations.csv"
    recording_path = REPORT_DIR / "extreme_value_recording_summary.csv"
    summary_path = REPORT_DIR / "extreme_value_investigation_summary.txt"

    candidates.to_csv(candidate_path, index=False)
    top_observations.to_csv(top_path, index=False)
    recording_summary.to_csv(recording_path, index=False)

    total_candidate_rows = len(candidates)
    total_recordings_with_candidates = (
        int((recording_summary["n_candidate_epoch_channel_rows"] > 0).sum())
        if not recording_summary.empty else 0
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("EEG EXTREME-VALUE INVESTIGATION SUMMARY\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Feature files found: {files_found}\n")
        f.write(f"Files that could not be processed: {len(files_failed)}\n")
        f.write(f"Robust-z threshold: {ROBUST_Z_THRESHOLD}\n")
        f.write("Positive features are log10-transformed before robust scoring.\n")
        f.write("Scores are calculated separately for each recording and channel.\n\n")

        f.write("CANDIDATE SUMMARY\n")
        f.write("-" * 72 + "\n")
        f.write(f"Candidate epoch-channel rows: {total_candidate_rows}\n")
        f.write(f"Recordings containing candidates: {total_recordings_with_candidates}\n\n")

        if not recording_summary.empty:
            for group in GROUPS:
                sub = recording_summary[recording_summary["group"] == group]
                if sub.empty:
                    continue
                f.write(f"[{group}]\n")
                f.write(f"Recordings processed: {len(sub)}\n")
                f.write(
                    "Candidate epoch-channel rows: "
                    f"{int(sub['n_candidate_epoch_channel_rows'].sum())}\n"
                )
                f.write(
                    "Recordings with at least one candidate: "
                    f"{int((sub['n_candidate_epoch_channel_rows'] > 0).sum())}\n"
                )
                f.write(
                    f"Maximum robust z-score: {sub['maximum_robust_z'].max():.3f}\n\n"
                )

        f.write("INTERPRETATION\n")
        f.write("-" * 72 + "\n")
        f.write(
            "A candidate is an epoch-channel observation whose robust z-score "
            "for at least one selected feature is at least the configured "
            "threshold. The score is calculated relative to the same channel "
            "within the same recording. This is a screening rule, not a "
            "clinical threshold and not proof of artifact or seizure activity.\n\n"
        )
        f.write(
            "The top-observations file separately lists the largest raw values "
            "per group and feature. This can reveal recordings with generally "
            "high values even when those values are not unusual relative to "
            "their own recording baseline.\n\n"
        )
        f.write(
            "Do not delete or clip candidates automatically. Inspect the "
            "corresponding epoch waveform, all channels, neighboring epochs, "
            "and annotations before deciding how to handle an observation.\n"
        )

        if files_failed:
            f.write("\nFILES NOT PROCESSED\n")
            f.write("-" * 72 + "\n")
            for item in files_failed:
                f.write(
                    f"{item['group']}/{item['recording_id']}: {item['error']}\n"
                )

    print("\n" + "=" * 72)
    print("EXTREME-VALUE INVESTIGATION COMPLETE")
    print("=" * 72)
    print(f"Feature files found: {files_found}")
    print(f"Files not processed: {len(files_failed)}")
    print(f"Candidate epoch-channel rows: {total_candidate_rows}")
    print(f"Recordings containing candidates: {total_recordings_with_candidates}")
    print("\nReports saved:")
    print(summary_path)
    print(candidate_path)
    print(top_path)
    print(recording_path)


if __name__ == "__main__":
    main()
