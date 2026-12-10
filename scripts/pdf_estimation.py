#!/usr/bin/env python
"""
PDF estimation for whole-recording EEG healthy-vs-epileptic study.

Input:
  derived/recording_features/recording_features_all.csv.gz

Outputs:
  results/pdf_estimation/
    approach_B_whole_recording/
    approach_A_channel_wise/
    pdf_estimation_summary.txt

This stage estimates and diagnoses class-conditional PDFs only.
It does NOT select test statistics, thresholds, combine likelihood ratios,
calculate ROC/AUC, or train a classifier.
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import gaussian_kde

CLASSES = ("healthy", "epileptic")
STATISTICS = ("mean", "std", "median", "iqr", "q90", "q95", "min", "max")
META = {"group", "recording_id", "channel", "feature", "n_epochs"}
CHANNELS_EXPECTED = 19
FEATURES_EXPECTED = 20


def safe_slug(value: str) -> str:
    return str(value).replace("/", "_").replace("\\", "_").replace(" ", "_")


def load_and_validate(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, compression="infer")
    required = META | set(STATISTICS)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")

    df = df.copy()
    df["group"] = df["group"].astype(str).str.lower().str.strip()
    df["recording_id"] = df["recording_id"].astype(str)
    df["channel"] = df["channel"].astype(str)
    df["feature"] = df["feature"].astype(str)
    df = df[df["group"].isin(CLASSES)].copy()

    if df.duplicated(["recording_id", "channel", "feature"]).any():
        raise ValueError("Duplicate recording-channel-feature rows found.")
    inconsistent = df.groupby("recording_id")["group"].nunique()
    if (inconsistent > 1).any():
        raise ValueError("At least one recording has inconsistent class labels.")

    for col in STATISTICS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if not np.isfinite(df[list(STATISTICS)].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite or missing values found in summary columns.")

    counts = df.groupby("group")["recording_id"].nunique().to_dict()
    if counts.get("healthy", 0) != 99 or counts.get("epileptic", 0) != 100:
        warnings.warn(f"Expected 99/100 recordings; found {counts}. Continuing.")

    channel_counts = df.groupby("recording_id")["channel"].nunique()
    if not (channel_counts == CHANNELS_EXPECTED).all():
        warnings.warn("Not every recording has exactly 19 channels.")

    per_recording = df.groupby("recording_id").agg(
        rows=("feature", "size"),
        n_channels=("channel", "nunique"),
        n_features=("feature", "nunique"),
    )
    if not ((per_recording["rows"] == 380) &
            (per_recording["n_channels"] == 19) &
            (per_recording["n_features"] == 20)).all():
        warnings.warn("Some recordings differ from the expected 380-row structure.")

    return df


def channel_aggregate(df: pd.DataFrame, method: str) -> pd.DataFrame:
    keys = ["group", "recording_id", "feature"]
    if method == "median":
        agg = df.groupby(keys, as_index=False)[list(STATISTICS)].median()
    elif method == "mean":
        agg = df.groupby(keys, as_index=False)[list(STATISTICS)].mean()
    elif method == "trimmed_mean":
        def trimmed(x):
            return stats.trim_mean(x.to_numpy(dtype=float), proportiontocut=0.10)
        pieces = []
        for stat_name in STATISTICS:
            s = (df.groupby(keys)[stat_name]
                   .apply(trimmed).rename(stat_name))
            pieces.append(s)
        agg = pd.concat(pieces, axis=1).reset_index()
    else:
        raise ValueError(method)
    agg.insert(3, "channel_aggregation", method)
    return agg


def candidate_names(feature: str, statistic: str, x: np.ndarray):
    # Candidate families are selected from observed support, not from class labels.
    x = np.asarray(x, dtype=float)
    bounded_unit = (
        (feature.endswith("relative_power") or feature == "spectral_entropy")
        and np.min(x) >= 0 and np.max(x) <= 1
        and statistic not in {"std", "iqr"}
    )
    positive = (
        feature in {
            "variance_uV2", "std_uV", "rms_uV", "peak_to_peak_uV",
            "line_length_uV", "hjorth_mobility", "hjorth_complexity",
            "total_power_0p5_40_uV2", "delta_power_uV2", "theta_power_uV2",
            "alpha_power_uV2", "beta_power_uV2", "iqr"
        }
        or statistic in {"std", "iqr"}
    )
    if bounded_unit:
        return ["beta", "kde"]
    if positive:
        return ["lognorm", "gamma", "weibull_min", "norm", "t", "kde"]
    return ["norm", "t", "lognorm", "gamma", "kde"]


def fit_one(x: np.ndarray, family: str):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 8 or np.ptp(x) <= np.finfo(float).eps * max(1.0, abs(x).max()):
        raise ValueError("Insufficient variation or fewer than 8 observations.")

    eps = 1e-9
    if family == "norm":
        params = stats.norm.fit(x)
        logpdf = stats.norm.logpdf(x, *params)
        dist = stats.norm
        k = 2
    elif family == "t":
        # scipy.stats.t.fit can spend a long time in its unconstrained
        # default optimizer. Optimize transformed parameters with bounds.
        from scipy.optimize import minimize

        x_med = float(np.median(x))
        x_std = float(np.std(x, ddof=1))
        if not np.isfinite(x_std) or x_std <= 0:
            raise ValueError("Cannot initialize Student-t fit.")
        def objective(theta):
            df_t = float(np.exp(theta[0]))
            loc_t = float(theta[1])
            scale_t = float(np.exp(theta[2]))
            ll = stats.t.logpdf(x, df_t, loc=loc_t, scale=scale_t)
            if not np.isfinite(ll).all():
                return 1e100
            return -float(ll.sum())

        df0 = 8.0
        scale0 = max(x_std * np.sqrt((df0 - 2.0) / df0), 1e-8)
        result = minimize(
            objective,
            x0=np.array([np.log(df0), x_med, np.log(scale0)]),
            method="L-BFGS-B",
            bounds=[(np.log(2.01), np.log(200.0)),
                    (float(np.min(x) - 2*x_std), float(np.max(x) + 2*x_std)),
                    (np.log(max(x_std*1e-4, 1e-10)), np.log(max(x_std*1e3, 1e-9)))],
            options={"maxiter": 250, "ftol": 1e-9}
        )
        if not result.success and not np.isfinite(result.fun):
            raise ValueError(f"Student-t optimizer failed: {result.message}")
        params = (float(np.exp(result.x[0])), float(result.x[1]),
                  float(np.exp(result.x[2])))
        logpdf = stats.t.logpdf(x, *params)
        dist = stats.t
        k = 3
    elif family == "lognorm":
        if np.any(x <= 0):
            raise ValueError("Log-normal requires strictly positive data.")
        params = stats.lognorm.fit(x, floc=0)
        logpdf = stats.lognorm.logpdf(x, *params)
        dist = stats.lognorm
        k = 2
    elif family == "gamma":
        if np.any(x <= 0):
            raise ValueError("Gamma requires strictly positive data.")
        params = stats.gamma.fit(x, floc=0)
        logpdf = stats.gamma.logpdf(x, *params)
        dist = stats.gamma
        k = 2
    elif family == "weibull_min":
        if np.any(x <= 0):
            raise ValueError("Weibull requires strictly positive data.")
        params = stats.weibull_min.fit(x, floc=0)
        logpdf = stats.weibull_min.logpdf(x, *params)
        dist = stats.weibull_min
        k = 2
    elif family == "beta":
        if np.any(x <= 0) or np.any(x >= 1):
            raise ValueError("Beta candidate requires values strictly inside (0,1).")
        params = stats.beta.fit(x, floc=0, fscale=1)
        logpdf = stats.beta.logpdf(x, *params)
        dist = stats.beta
        k = 2
    elif family == "kde":
        kde = gaussian_kde(x, bw_method="scott")
        dens = np.maximum(kde.evaluate(x), eps)
        logpdf = np.log(dens)
        return {
            "family": "kde_scott", "params": {"bandwidth_factor": float(kde.factor)},
            "loglik": float(logpdf.sum()), "aic": np.nan, "bic": np.nan,
            "k": np.nan, "dist": None, "kde": kde
        }
    else:
        raise ValueError(family)

    if not np.isfinite(logpdf).all():
        raise ValueError("Non-finite log density.")
    ll = float(logpdf.sum())
    return {
        "family": family,
        "params": {f"p{i+1}": float(v) for i, v in enumerate(params)},
        "loglik": ll,
        "aic": float(2 * k - 2 * ll),
        "bic": float(k * math.log(n) - 2 * ll),
        "k": k,
        "dist": dist,
        "fitted_params": params,
        "kde": None,
    }


def fit_candidates(x, feature, statistic):
    rows, fitted, gof = [], [], []
    for family in candidate_names(feature, statistic, x):
        try:
            result = fit_one(x, family)
            rows.append({
                "family": result["family"], "n": len(x),
                "log_likelihood_at_observations": result["loglik"],
                "n_parameters": result["k"], "AIC": result["aic"],
                "BIC": result["bic"], "status": "FIT",
                "parameters_json": json.dumps(result["params"], sort_keys=True),
                "diagnostic_note": (
                    "KDE is non-parametric; AIC/BIC not defined."
                    if result["family"].startswith("kde") else
                    "In-sample fit criterion; use plots/diagnostics too."
                )
            })
            fitted.append(result)
            if result["family"].startswith("kde"):
                gof.append({
                    "family": result["family"], "KS_D_statistic": np.nan,
                    "note": "KDE empirical-CDF distance not calculated."
                })
            else:
                dist = result["dist"]
                params = result["fitted_params"]
                d_stat = stats.kstest(
                    x, lambda v: dist.cdf(v, *params)
                ).statistic
                gof.append({
                    "family": result["family"],
                    "KS_D_statistic": float(d_stat),
                    "note": "Descriptive only; no p-value because parameters were fitted on these data."
                })
        except Exception as exc:
            rows.append({
                "family": family, "n": len(x), "log_likelihood_at_observations": np.nan,
                "n_parameters": np.nan, "AIC": np.nan, "BIC": np.nan,
                "status": f"SKIPPED: {type(exc).__name__}: {exc}",
                "parameters_json": "", "diagnostic_note": ""
            })
    valid = [r for r in fitted if np.isfinite(r["bic"])]
    best = min(valid, key=lambda r: r["bic"]) if valid else None
    if best is None:
        # KDE remains available as a descriptive density if all parametric families fail.
        best = next((r for r in fitted if r["family"].startswith("kde")), None)
    return rows, best, gof


def evaluate_density(best, xgrid):
    if best is None:
        return np.full_like(xgrid, np.nan, dtype=float)
    if best["family"].startswith("kde"):
        return best["kde"].evaluate(xgrid)
    return best["dist"].pdf(xgrid, *best["fitted_params"])


def save_density_plot(x0, x1, best0, best1, title, outpath):
    allx = np.concatenate([x0, x1])
    lo, hi = np.quantile(allx, [0.005, 0.995])
    if not np.isfinite(lo + hi) or hi <= lo:
        lo, hi = float(np.min(allx)), float(np.max(allx))
    pad = 0.12 * (hi - lo if hi > lo else max(1.0, abs(lo)))
    grid = np.linspace(lo - pad, hi + pad, 500)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(x0, bins="fd", density=True, histtype="step", linewidth=1.5,
            label=f"Healthy empirical (n={len(x0)})")
    ax.hist(x1, bins="fd", density=True, histtype="step", linewidth=1.5,
            label=f"Epileptic empirical (n={len(x1)})")
    if best0 is not None:
        ax.plot(grid, evaluate_density(best0, grid), linewidth=2,
                label=f"Healthy fit: {best0['family']}")
    if best1 is not None:
        ax.plot(grid, evaluate_density(best1, grid), linewidth=2,
                label=f"Epileptic fit: {best1['family']}")
    ax.set_title(title)
    ax.set_xlabel("Recording-level measurement")
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def run_pdf_grid(data, mode, outdir: Path, context_cols):
    outdir.mkdir(parents=True, exist_ok=True)
    plots_dir = outdir / "plots"
    plots_dir.mkdir(exist_ok=True)
    fit_rows, summary_rows, gof_rows = [], [], []

    features = sorted(data["feature"].unique())
    for feature in features:
        for statistic in STATISTICS:
            contexts = (data[context_cols].drop_duplicates().to_dict("records")
                        if context_cols else [{}])
            for context in contexts:
                subset = data[data["feature"] == feature]
                for col, val in context.items():
                    subset = subset[subset[col] == val]
                x_by_class = {
                    group: subset.loc[subset["group"] == group, statistic]
                              .to_numpy(dtype=float)
                    for group in CLASSES
                }
                if any(len(x_by_class[g]) < 8 for g in CLASSES):
                    summary_rows.append({
                        **context, "feature": feature, "statistic": statistic,
                        "status": "SKIPPED: fewer than 8 recordings in a class"
                    })
                    continue

                best_by_class = {}
                for group in CLASSES:
                    rows, best, gof = fit_candidates(
                        x_by_class[group], feature, statistic
                    )
                    best_by_class[group] = best
                    for row in rows:
                        fit_rows.append({
                            "approach": mode, **context, "feature": feature,
                            "statistic": statistic, "group": group, **row
                        })
                    for candidate in gof:
                        gof_rows.append({
                            "approach": mode, **context, "feature": feature,
                            "statistic": statistic, "group": group,
                            **candidate
                        })

                b0, b1 = best_by_class["healthy"], best_by_class["epileptic"]
                # KDE fallback is allowed for visual density only; parametric BIC winner
                # is selected independently within each class.
                plot_id = "__".join(
                    [safe_slug(feature), statistic] +
                    [f"{safe_slug(k)}-{safe_slug(v)}" for k, v in context.items()]
                )
                save_density_plot(
                    x_by_class["healthy"], x_by_class["epileptic"],
                    b0, b1, f"{mode}: {feature} / {statistic} " +
                    " ".join(f"{k}={v}" for k, v in context.items()),
                    plots_dir / f"{plot_id}.png"
                )
                for group, best in best_by_class.items():
                    summary_rows.append({
                        "approach": mode, **context, "feature": feature,
                        "statistic": statistic, "group": group,
                        "n_recordings": len(x_by_class[group]),
                        "selected_family_by_BIC": (
                            best["family"] if best and np.isfinite(best["bic"])
                            else "no_parametric_BIC_winner"
                        ),
                        "selected_BIC": (
                            best["bic"] if best and np.isfinite(best["bic"]) else np.nan
                        ),
                        "status": "FIT" if best else "NO_FIT"
                    })

    pd.DataFrame(fit_rows).to_csv(outdir / "distribution_fit_comparison.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(outdir / "selected_fit_summary.csv", index=False)
    pd.DataFrame(gof_rows).to_csv(outdir / "goodness_of_fit.csv", index=False)


def fitted_candidates_for_gof(x, feature, statistic):
    """Return descriptive empirical-CDF distance for each fitted parametric family."""
    rows = []
    x = np.asarray(x, dtype=float)
    for family in candidate_names(feature, statistic, x):
        try:
            fit = fit_one(x, family)
            if fit["family"].startswith("kde"):
                rows.append({
                    "family": fit["family"], "KS_D_statistic": np.nan,
                    "note": "KDE empirical-CDF distance not calculated."
                })
                continue
            dist = fit["dist"]
            params = fit["fitted_params"]
            d_stat = stats.kstest(x, lambda v: dist.cdf(v, *params)).statistic
            rows.append({
                "family": family, "KS_D_statistic": float(d_stat),
                "note": "Descriptive only; no p-value because parameters were fitted on these data."
            })
        except Exception as exc:
            rows.append({
                "family": family, "KS_D_statistic": np.nan,
                "note": f"Not available: {type(exc).__name__}: {exc}"
            })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path,
        default=Path("derived/recording_features/recording_features_all.csv.gz")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("results/pdf_estimation")
    )
    args = parser.parse_args()

    df = load_and_validate(args.input)
    args.output.mkdir(parents=True, exist_ok=True)

    # Approach B: one row per recording and feature after channel aggregation.
    bdir = args.output / "approach_B_whole_recording"
    bdir.mkdir(parents=True, exist_ok=True)
    b_frames = []
    for method in ("median", "mean", "trimmed_mean"):
        b_frames.append(channel_aggregate(df, method))
    bdata = pd.concat(b_frames, ignore_index=True)
    bdata.to_csv(bdir / "aggregated_recording_data.csv", index=False)
    run_pdf_grid(
        bdata, "Approach B whole-recording",
        bdir, ["channel_aggregation"]
    )

    # Approach A: each recording-channel pair is one observation for that channel.
    adir = args.output / "approach_A_channel_wise"
    adir.mkdir(parents=True, exist_ok=True)
    adata = df[["group", "recording_id", "channel", "feature"] +
               list(STATISTICS)].copy()
    adata.to_csv(adir / "channel_level_input_data.csv", index=False)
    run_pdf_grid(
        adata, "Approach A channel-wise",
        adir, ["channel"]
    )

    counts = df.groupby("group")["recording_id"].nunique().to_dict()
    n_features = df["feature"].nunique()
    n_channels = df["channel"].nunique()
    report = [
        "PDF ESTIMATION SUMMARY",
        "======================",
        f"Input: {args.input}",
        f"Output: {args.output}",
        f"Recordings by class: {counts}",
        f"Channels: {n_channels}",
        f"Features: {n_features}",
        f"Recording summary statistics: {', '.join(STATISTICS)}",
        "",
        "Approach B: median, mean, and 10% trimmed mean across channels.",
        "Approach A: channel-specific distributions.",
        "PDFs were fitted separately for healthy and epileptic classes.",
        "Candidate families were selected by support and feature/statistic type.",
        "Parametric family selection uses minimum BIC within each class.",
        "KDE is included as a non-parametric visual reference; it has no AIC/BIC here.",
        "",
        "IMPORTANT LIMITATIONS:",
        "- This stage does not select test statistics or thresholds.",
        "- This stage does not calculate likelihood ratios, ROC/AUC, or detector performance.",
        "- No channel likelihood ratios are multiplied.",
        "- The eight summaries and 20 features are not treated as independent evidence.",
        "- BIC is an in-sample model-selection criterion, not proof of a correct model.",
        "- goodness_of_fit.csv reports descriptive KS distances only; no ordinary",
        "  KS p-values are reported because parameters were fitted on these data.",
        "- Fits use the supplied full recording table. Before inferential testing or",
        "  performance evaluation, PDFs must be refit using only the designated",
        "  training portion of the user's existing validation split.",
    ]
    (args.output / "pdf_estimation_summary.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )
    print("\n".join(report))
    print("\nPDF estimation complete.")


if __name__ == "__main__":
    main()
