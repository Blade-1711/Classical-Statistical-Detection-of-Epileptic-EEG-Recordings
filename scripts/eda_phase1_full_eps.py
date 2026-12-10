"""FULL Phase 1 EDA for the EEG two-level statistical framework. All figures are exported as EPS vector files. Histograms use unfilled step outlines because EPS does not support transparency.

Run from the project root:
    python -m scripts.eda_phase1_full

Approach A (epoch-level):
 - pooled epoch distributions (channel-pooled descriptive view)
 - equal-total-weight-per-recording distributions
 - ECDFs
 - recording/channel-wise lag-1 autocorrelation and approximate ESS diagnostics

Approach B (recording-level):
 - 80 plots: 20 features x (mean, median) x (histogram, boxplot)
 - descriptive summaries and group contrasts
 - channel-specific summaries

No ML, feature selection, classifier fitting, threshold tuning, automatic epoch deletion,
or clipping. Epochs/channels are dependent; pooled plots are descriptive. ESS estimates
are approximate and should be interpreted cautiously for nonstationary EEG.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path.cwd()
EPOCH_ROOT = ROOT / "derived" / "epoch_features"
RECORDING_INPUT = ROOT / "derived" / "recording_features" / "recording_features_all.csv.gz"
OUT = ROOT / "results" / "eda_phase1_full"
A_EPOCH = OUT / "approach_A_epoch_level"
A_PLOTS = A_EPOCH / "plots"
B_RECORDING = OUT / "approach_B_recording_level"
B_PLOTS = B_RECORDING / "plots_80"
GROUPS = ["healthy", "epileptic"]
FEATURES = [
    "mean_uV", "variance_uV2", "std_uV", "rms_uV", "skewness", "excess_kurtosis",
    "peak_to_peak_uV", "line_length_uV", "hjorth_mobility", "hjorth_complexity",
    "total_power_0p5_40_uV2", "delta_power_uV2", "delta_relative_power",
    "theta_power_uV2", "theta_relative_power", "alpha_power_uV2", "alpha_relative_power",
    "beta_power_uV2", "beta_relative_power", "spectral_entropy",
]
RECORD_STATS = ["mean", "std", "median", "iqr", "q90", "q95", "min", "max"]


def finite_numeric(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()



def load_epoch_features():
    parts = []
    for group in GROUPS:
        folder = EPOCH_ROOT / group
        if not folder.exists():
            raise FileNotFoundError(f"Epoch feature folder not found: {folder}")
        files = sorted(folder.glob("*_features.csv.gz"))
        if not files:
            raise FileNotFoundError(f"No *_features.csv.gz files in {folder}")
        for file in files:
            df = pd.read_csv(file, compression="gzip")
            missing = set(["recording_id", "channel", "epoch_index"] + FEATURES) - set(df.columns)
            if missing:
                raise ValueError(f"{file.name} missing columns: {sorted(missing)}")
            if df["recording_id"].nunique() != 1:
                raise ValueError(f"Expected one recording in {file.name}")
            df["group"] = group
            parts.append(df[["group", "recording_id", "channel", "epoch_index"] + FEATURES])
    all_epochs = pd.concat(parts, ignore_index=True)
    if all_epochs.duplicated(["group", "recording_id", "channel", "epoch_index"]).any():
        raise ValueError("Duplicate epoch/channel keys in epoch feature files.")
    return all_epochs


def validate_recording_features(df):
    needed = {"group", "recording_id", "channel", "feature", *RECORD_STATS}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Recording aggregation file missing columns: {sorted(missing)}")
    observed = set(df.feature.unique())
    if observed != set(FEATURES):
        raise ValueError(f"Feature mismatch. Missing={set(FEATURES)-observed}; extra={observed-set(FEATURES)}")
    counts = df.groupby(["group", "recording_id"]).size()
    bad = counts[counts != 380]
    if len(bad):
        raise ValueError(f"Recording-level input validation failed: {len(bad)} recordings not 380 rows")
    if df.duplicated(["group", "recording_id", "channel", "feature"]).any():
        raise ValueError("Duplicate recording-level keys")


def weighted_hist(ax, values, weights, bins=50, label=None):
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    mask = np.isfinite(values) & np.isfinite(weights)
    if mask.sum():
        ax.hist(values[mask], bins=bins, density=True, weights=weights[mask], histtype="step", linewidth=1.5, label=label)


def plot_epoch_level(epoch_df):
    A_PLOTS.mkdir(parents=True, exist_ok=True)
    # For each feature: pooled epochs, equal-recording weighted distribution, and ECDF.
    summary_rows = []
    for feature in FEATURES:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for group in GROUPS:
            vals = finite_numeric(epoch_df.loc[epoch_df.group == group, feature])
            if len(vals):
                ax.hist(vals, bins=60, density=True, histtype="step", linewidth=1.5, label=f"{group} (epochs={len(vals):,})")
        ax.set_title(f"Approach A: pooled epoch distribution — {feature}")
        ax.set_xlabel(feature); ax.set_ylabel("Density"); ax.legend(); fig.tight_layout()
        fig.savefig(A_PLOTS / f"A1_pooled_hist_{feature}.eps", format="eps", bbox_inches="tight"); plt.close(fig)

        # Equal total mass per recording, split evenly among that recording's epochs AND channels.
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for group in GROUPS:
            sub = epoch_df[epoch_df.group == group].copy()
            n_by_rec = sub.groupby("recording_id")[feature].count()
            sub["weight"] = sub.recording_id.map(1.0 / n_by_rec)
            # Normalize group weights to sum to one; density histogram then compares recording-balanced empirical distributions.
            sub["weight"] /= sub["weight"].sum()
            weighted_hist(ax, sub[feature], sub.weight, bins=60, label=f"{group} (equal recording mass)")
        ax.set_title(f"Approach A: equal-recording-weighted epoch distribution — {feature}")
        ax.set_xlabel(feature); ax.set_ylabel("Weighted density"); ax.legend(); fig.tight_layout()
        fig.savefig(A_PLOTS / f"A2_equal_recording_hist_{feature}.eps", format="eps", bbox_inches="tight"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 5.5))
        for group in GROUPS:
            vals = finite_numeric(epoch_df.loc[epoch_df.group == group, feature]).sort_values().to_numpy()
            if len(vals):
                y = np.arange(1, len(vals)+1) / len(vals)
                # Thin plotting points for very large datasets while preserving sorted ECDF shape.
                stride = max(1, len(vals)//50000)
                ax.plot(vals[::stride], y[::stride], label=f"{group} (n={len(vals):,})")
        ax.set_title(f"Approach A: epoch ECDF — {feature}")
        ax.set_xlabel(feature); ax.set_ylabel("Empirical cumulative probability"); ax.legend(); fig.tight_layout()
        fig.savefig(A_PLOTS / f"A3_ecdf_{feature}.eps", format="eps", bbox_inches="tight"); plt.close(fig)

        for group in GROUPS:
            vals = finite_numeric(epoch_df.loc[epoch_df.group == group, feature])
            if len(vals):
                summary_rows.append({"group": group, "feature": feature, "n_epoch_channel_observations": len(vals),
                                   "mean": vals.mean(), "std": vals.std(ddof=1), "median": vals.median(),
                                   "iqr": vals.quantile(.75)-vals.quantile(.25), "mad_raw": (vals-vals.median()).abs().median(),
                                   "q01": vals.quantile(.01), "q05": vals.quantile(.05), "q95": vals.quantile(.95),
                                   "q99": vals.quantile(.99), "min": vals.min(), "max": vals.max(),
                                   "skewness": vals.skew(), "excess_kurtosis": vals.kurt()})
    pd.DataFrame(summary_rows).to_csv(A_EPOCH / "epoch_pooled_descriptive_statistics.csv", index=False)



def acf_and_ess(x, max_lag=None):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10 or np.std(x) == 0:
        return np.nan, np.nan, np.nan
    max_lag = min(max_lag or min(500, n//5), n-1)
    centered = x - x.mean()
    denom = np.dot(centered, centered)
    if denom <= 0: return np.nan, np.nan, np.nan
    acfs = []
    for lag in range(1, max_lag+1):
        acf = np.dot(centered[:-lag], centered[lag:]) / denom
        acfs.append(acf)
    # Initial positive sequence: stop at first non-positive ACF.
    positive = []
    for a in acfs:
        if a <= 0: break
        positive.append(a)
    tau = 1.0 + 2.0 * sum(positive)
    ess = min(float(n), max(1.0, n/tau))
    return float(acfs[0]) if acfs else np.nan, float(tau), ess


def dependence_analysis(epoch_df):
    rows = []
    for (group, recording, channel), sub in epoch_df.groupby(["group", "recording_id", "channel"]):
        sub = sub.sort_values("epoch_index")
        for feature in FEATURES:
            vals = finite_numeric(sub[feature]).to_numpy()
            lag1, tau, ess = acf_and_ess(vals)
            rows.append({"group": group, "recording_id": recording, "channel": channel, "feature": feature,
                        "n_epochs": len(vals), "lag1_autocorrelation": lag1,
                        "integrated_autocorrelation_time_approx": tau,
                        "effective_sample_size_approx": ess,
                        "ess_fraction_approx": ess/len(vals) if len(vals) and np.isfinite(ess) else np.nan})
    dep = pd.DataFrame(rows)
    dep.to_csv(A_EPOCH / "recording_channel_dependence_ess_approx.csv", index=False)
    # Group-wise summaries of dependence metrics; descriptive only.
    dep.groupby(["group", "feature"])[["lag1_autocorrelation", "integrated_autocorrelation_time_approx",
                                         "effective_sample_size_approx", "ess_fraction_approx"]].agg(
        ["count", "mean", "median", "std", "min", "max"]).to_csv(A_EPOCH / "dependence_group_summary.csv")
    for feature in FEATURES:
        fig, ax = plt.subplots(figsize=(8, 5))
        datasets = [finite_numeric(dep.loc[(dep.group == g) & (dep.feature == feature), "lag1_autocorrelation"]) for g in GROUPS]
        ax.boxplot(datasets, tick_labels=GROUPS, showfliers=True)
        ax.set_title(f"Recording/channel lag-1 autocorrelation — {feature}"); ax.set_ylabel("Lag-1 ACF"); fig.tight_layout()
        fig.savefig(A_PLOTS / f"A4_lag1_acf_box_{feature}.eps", format="eps", bbox_inches="tight"); plt.close(fig)


def recording_level_analysis(rec_df):
    B_RECORDING.mkdir(parents=True, exist_ok=True); B_PLOTS.mkdir(parents=True, exist_ok=True)
    # 80 required plots: 20 features x mean/median x histogram/boxplot.
    summaries = []
    contrasts = []
    channel_summaries = []
    for feature in FEATURES:
        for stat in ["mean", "median"]:
            sub = rec_df.loc[rec_df.feature == feature, ["group", "recording_id", "channel", "feature", stat]].copy()
            sub[stat] = pd.to_numeric(sub[stat], errors="coerce")
            sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
            # Histogram plot, comparing groups using common bins.
            fig, ax = plt.subplots(figsize=(9, 5.5))
            for group in GROUPS:
                vals = sub.loc[sub.group == group, stat].to_numpy()
                if len(vals): ax.hist(vals, bins=40, density=True, histtype="step", linewidth=1.5, label=f"{group} (n recording-channel={len(vals)})")
            ax.set_title(f"Approach B: {feature} — recording {stat} distribution")
            ax.set_xlabel(f"Epoch-level {stat} per recording/channel"); ax.set_ylabel("Density"); ax.legend(); fig.tight_layout()
            fig.savefig(B_PLOTS / f"B_hist_{feature}_{stat}.eps", format="eps", bbox_inches="tight"); plt.close(fig)
            # Boxplot, same observational unit (recording-channel rows); note channel dependence.
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            box_vals = [sub.loc[sub.group == g, stat].to_numpy() for g in GROUPS]
            ax.boxplot(box_vals, tick_labels=GROUPS, showfliers=True)
            ax.set_title(f"Approach B: {feature} — recording {stat} boxplot")
            ax.set_ylabel(f"Epoch-level {stat} per recording/channel"); fig.tight_layout()
            fig.savefig(B_PLOTS / f"B_box_{feature}_{stat}.eps", format="eps", bbox_inches="tight"); plt.close(fig)
            # Descriptive summaries: pooled recording-channel rows, explicitly not independent.
            for group in GROUPS:
                vals = finite_numeric(sub.loc[sub.group == group, stat])
                if len(vals):
                    summaries.append({"group": group, "feature": feature, "recording_stat": stat,
                                    "n_recording_channel_observations": len(vals), "mean": vals.mean(),
                                    "std": vals.std(ddof=1), "median": vals.median(),
                                    "iqr": vals.quantile(.75)-vals.quantile(.25),
                                    "q10": vals.quantile(.10), "q90": vals.quantile(.90),
                                    "min": vals.min(), "max": vals.max(), "skewness": vals.skew(),
                                    "excess_kurtosis": vals.kurt()})
            h = finite_numeric(sub.loc[sub.group == "healthy", stat]); e = finite_numeric(sub.loc[sub.group == "epileptic", stat])
            contrasts.append({"feature": feature, "recording_stat": stat,
                            "healthy_n_recording_channel_obs": len(h), "epileptic_n_recording_channel_obs": len(e),
                            "healthy_mean": h.mean(), "epileptic_mean": e.mean(),
                            "mean_diff_epileptic_minus_healthy": e.mean()-h.mean(),
                            "healthy_median": h.median(), "epileptic_median": e.median(),
                            "median_diff_epileptic_minus_healthy": e.median()-h.median(),
                            "healthy_iqr": h.quantile(.75)-h.quantile(.25),
                            "epileptic_iqr": e.quantile(.75)-e.quantile(.25)})
            # Channel-specific group descriptives, avoids mixing electrode locations.
            for channel in sorted(sub.channel.unique()):
                for group in GROUPS:
                    vals = finite_numeric(sub.loc[(sub.channel == channel) & (sub.group == group), stat])
                    if len(vals):
                        channel_summaries.append({"group": group, "channel": channel, "feature": feature,
                                              "recording_stat": stat, "n_recordings": len(vals),
                                              "mean": vals.mean(), "std": vals.std(ddof=1),
                                              "median": vals.median(), "iqr": vals.quantile(.75)-vals.quantile(.25),
                                              "q10": vals.quantile(.10), "q90": vals.quantile(.90),
                                              "min": vals.min(), "max": vals.max(), "skewness": vals.skew()})
    pd.DataFrame(summaries).to_csv(B_RECORDING / "recording_level_descriptive_statistics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(B_RECORDING / "recording_level_group_contrasts_descriptive.csv", index=False)
    pd.DataFrame(channel_summaries).to_csv(B_RECORDING / "channel_specific_descriptive_statistics.csv", index=False)

    # Sensitivity of recording-level group summaries to approximate effective-information weights.
    # Match each recording/channel/feature row to Approach A ESS; use equal weights as baseline.
    ess_path = A_EPOCH / "recording_channel_dependence_ess_approx.csv"
    if ess_path.exists():
        ess_df = pd.read_csv(ess_path)
        weighted_rows = []
        extreme_rows = []
        for feature in FEATURES:
            for stat in ["mean", "median"]:
                sub = rec_df.loc[rec_df.feature == feature, ["group", "recording_id", "channel", "feature", stat]].copy()
                sub[stat] = pd.to_numeric(sub[stat], errors="coerce")
                sub = sub.replace([np.inf, -np.inf], np.nan).dropna()
                sub = sub.merge(ess_df[["group", "recording_id", "channel", "feature", "effective_sample_size_approx"]],
                              on=["group", "recording_id", "channel", "feature"], how="left")
                for group in GROUPS:
                    g = sub[sub.group == group].copy()
                    g["ess_weight"] = pd.to_numeric(g.effective_sample_size_approx, errors="coerce")
                    g = g.dropna(subset=["ess_weight"])
                    if not len(g): continue
                    # ESS weights are capped at raw epoch count and normalized; this is a sensitivity analysis, not a final PDF estimator.
                    w = g.ess_weight.to_numpy(dtype=float)
                    w = np.clip(w, 1.0, None)
                    x = g[stat].to_numpy(dtype=float)
                    equal_mean = float(np.mean(x))
                    info_mean = float(np.average(x, weights=w))
                    weighted_rows.append({"group": group, "feature": feature, "recording_stat": stat,
                                         "n_recording_channel_rows": len(g), "equal_weight_mean": equal_mean,
                                         "ess_weighted_mean_sensitivity": info_mean,
                                         "difference_weighted_minus_equal": info_mean-equal_mean,
                                         "ess_weight_sum": float(w.sum()),
                                         "weighting_note": "ESS-derived sensitivity; channel rows are dependent; not primary population weighting"})
                    g["value"] = x
                    top = g.nlargest(10, "value")[["group", "recording_id", "channel", "value"]]
                    top["feature"] = feature; top["recording_stat"] = stat; top["rank_type"] = "largest"
                    low = g.nsmallest(10, "value")[["group", "recording_id", "channel", "value"]]
                    low["feature"] = feature; low["recording_stat"] = stat; low["rank_type"] = "smallest"
                    extreme_rows.extend([top, low])
        pd.DataFrame(weighted_rows).to_csv(B_RECORDING / "equal_vs_ess_weighting_sensitivity.csv", index=False)
        if extreme_rows:
            pd.concat(extreme_rows, ignore_index=True).to_csv(B_RECORDING / "extreme_recording_summary_candidates.csv", index=False)


def main():
    for folder in [OUT, A_EPOCH, A_PLOTS, B_RECORDING, B_PLOTS]: folder.mkdir(parents=True, exist_ok=True)
    print("Loading epoch-level feature files...")
    epochs = load_epoch_features()
    print(f"Epoch rows: {len(epochs):,}; recordings: {epochs.recording_id.nunique()}; features: {len(FEATURES)}")
    print("Loading recording-level aggregation...")
    rec = pd.read_csv(RECORDING_INPUT, compression="gzip")
    validate_recording_features(rec)
    print("Running Approach A epoch distributions...")
    plot_epoch_level(epochs)
    print("Running epoch dependence / ESS approximations...")
    dependence_analysis(epochs)
    print("Running Approach B recording-level analysis (80 plots)...")
    recording_level_analysis(rec)
    # Summary/report of counts and key limitations.
    report = [
        "FULL PHASE 1 EDA — TWO-LEVEL STATISTICAL FRAMEWORK", "="*55,
        f"Epoch feature rows: {len(epochs):,}", f"Epoch recordings: {epochs.recording_id.nunique()}",
        f"Epoch channels: {epochs.channel.nunique()}", f"Features: {sum(c in epochs.columns for c in FEATURES)}",
        f"Recording feature rows: {len(rec):,}", f"Recording-level EPS plots generated: {len(list(B_PLOTS.glob('*.eps')))} (target 80)",
        f"Approach A EPS plots generated: {len(list(A_PLOTS.glob('*.eps')))}", "",
        "Approach A: epoch pooled distributions, equal recording-weighted distributions, ECDFs, and approximate autocorrelation/ESS.",
        "Approach B: recording-level mean and median histograms and boxplots (80 core plots).",
        "Additional recording-level descriptive summaries and channel-specific tables included.", "",
        "Interpretation cautions:",
        "- Epochs within recordings are dependent; pooled epoch-channel observations are descriptive.",
        "- Channels within recordings are dependent; recording-channel rows are not independent patients.",
        "- ESS/autocorrelation calculations are approximate and based on epoch order within channel.",
        "- Equal-recording weighting treats each recording as one contribution to the group distribution.",
        "- No observations are automatically removed or clipped.",
        "- No ML, feature selection, classifier fitting, or threshold tuning is performed.",
        "- This is exploratory statistical characterization, not clinical validation.",
    ]
    (OUT / "phase1_full_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\nPhase 1 complete.")
    print(f"Output folder: {OUT}")
    print(f"Approach B EPS plots: {len(list(B_PLOTS.glob('*.eps')))}")
    print(f"Approach A EPS plots: {len(list(A_PLOTS.glob('*.eps')))}")

if __name__ == "__main__":
    main()
