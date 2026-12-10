"""Configurable univariate likelihood-ratio EEG detector.

Default behaviour:
- Uses all 20 features x 8 recording-level statistics (160 tests).
- Uses Approach B's primary channel aggregation: median across channels.
- Loads the BIC-selected healthy/epileptic PDF models from the PDF-estimation output.
- Runs simple-LR and minimum-risk LR detectors for every selected test.
- Saves TWO EPS ROC plots per test (same ROC curve, different highlighted operating points).
- Creates a new timestamped output folder on every run.

Run from the project root:
    python -m scripts.detector_analysis
"""
from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import lognorm, t as student_t, gamma, weibull_min, norm, beta
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# ============================ USER CONFIGURATION ============================
INPUT = Path("results/pdf_estimation/approach_B_whole_recording/aggregated_recording_data.csv")
FIT_TABLE = Path("results/pdf_estimation/approach_B_whole_recording/distribution_fit_comparison.csv")
OUTPUT_ROOT = Path("results/detector_analysis")

# Misclassification costs (change these for different risk preferences)
FALSE_POSITIVE_COST = 0.9   # Healthy recording classified as epileptic
FALSE_NEGATIVE_COST = 1.0   # Epileptic recording classified as healthy

# Class priors (TUNABLE independently of the feature PDFs).
# These must be probabilities that sum to 1.
# Example below: assume 90% healthy and 10% epileptic in the target population.
P_H0 = 0.5
P_H1 = 0.5

# Fixed baseline LR threshold. This detector remains a simple LR rule.
# The minimum-risk threshold is calculated automatically from costs and priors.
SIMPLE_LR_THRESHOLD = 1.0

# None = automatically run every available feature/statistic combination
# under the primary channel_aggregation='median' approach (normally 160).
# Or specify a subset, e.g.:
# SELECTED_TESTS = [("peak_to_peak_uV", "q90"), ("alpha_power_uV2", "median")]
SELECTED_TESTS = None
CHANNEL_AGGREGATION = "median"
# ============================================================================


def scipy_distribution(family):
    mapping = {
        "lognorm": lognorm,
        "t": student_t,
        "gamma": gamma,
        "weibull_min": weibull_min,
        "norm": norm,
        "beta": beta,
    }
    if family not in mapping:
        raise ValueError(f"Unsupported fitted distribution family: {family}")
    return mapping[family]


def unpack_params(family, params_json):
    p = json.loads(params_json) if isinstance(params_json, str) else params_json
    if family == "norm":
        return (p["p1"], p["p2"])
    if family in {"lognorm", "gamma", "weibull_min", "t"}:
        return (p["p1"], p["p2"], p["p3"])
    if family == "beta":
        return (p["p1"], p["p2"], p["p3"], p["p4"])
    raise ValueError(f"Unsupported family: {family}")


def log_pdf(x, model):
    family, params = model
    dist = scipy_distribution(family)
    return dist.logpdf(x, *params)


def load_model_library(fit_path):
    if not fit_path.exists():
        raise FileNotFoundError(
            f"Cannot find fitted-PDF comparison table: {fit_path}. "
            "Check that the PDF-estimation results are in the expected folder."
        )
    fits = pd.read_csv(fit_path)
    required = {"channel_aggregation", "feature", "statistic", "group", "family", "BIC", "status", "parameters_json"}
    missing = required - set(fits.columns)
    if missing:
        raise ValueError(f"PDF fit table is missing columns: {sorted(missing)}")

    fits = fits[
        (fits["channel_aggregation"] == CHANNEL_AGGREGATION) &
        (fits["status"] == "FIT") &
        np.isfinite(pd.to_numeric(fits["BIC"], errors="coerce"))
    ].copy()
    fits["BIC"] = pd.to_numeric(fits["BIC"], errors="coerce")

    # Select the minimum-BIC fitted family independently for each class.
    idx = fits.groupby(["feature", "statistic", "group"])["BIC"].idxmin()
    best = fits.loc[idx]

    library = {}
    for (feature, statistic), pair in best.groupby(["feature", "statistic"]):
        by_group = {row.group: row for row in pair.itertuples(index=False)}
        if not {"healthy", "epileptic"}.issubset(by_group):
            continue
        models = {}
        for group in ("healthy", "epileptic"):
            row = by_group[group]
            params = unpack_params(row.family, row.parameters_json)
            models[group] = (row.family, params)
        library[(feature, statistic)] = models

    if not library:
        raise ValueError("No complete healthy/epileptic fitted PDF pairs were found.")
    return library


def validate_configuration():
    values = {
        "FALSE_POSITIVE_COST": FALSE_POSITIVE_COST,
        "FALSE_NEGATIVE_COST": FALSE_NEGATIVE_COST,
        "P_H0": P_H0,
        "P_H1": P_H1,
        "SIMPLE_LR_THRESHOLD": SIMPLE_LR_THRESHOLD,
    }
    for name, value in values.items():
        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number; got {value}.")

    if FALSE_POSITIVE_COST < 0 or FALSE_NEGATIVE_COST < 0:
        raise ValueError("Misclassification costs must be non-negative.")
    if P_H0 <= 0 or P_H1 <= 0:
        raise ValueError("P_H0 and P_H1 must both be greater than zero.")
    if not np.isclose(P_H0 + P_H1, 1.0, atol=1e-9):
        raise ValueError(
            f"Priors must sum to 1. Got P_H0 + P_H1 = {P_H0 + P_H1:.12g}. "
            "For example, use P_H0=0.90 and P_H1=0.10."
        )
    if SIMPLE_LR_THRESHOLD <= 0:
        raise ValueError("SIMPLE_LR_THRESHOLD must be greater than zero.")


def main():
    validate_configuration()
    if not INPUT.exists():
        raise FileNotFoundError(f"Cannot find recording data: {INPUT}")
    data = pd.read_csv(INPUT)
    required = {"group", "recording_id", "feature", "channel_aggregation"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Recording data CSV is missing columns: {sorted(missing)}")

    model_library = load_model_library(FIT_TABLE)
    tests = sorted(model_library) if SELECTED_TESTS is None else list(SELECTED_TESTS)
    unknown = [key for key in tests if key not in model_library]
    if unknown:
        raise ValueError(f"No complete BIC-selected PDF pair found for: {unknown}")
    if len(set(tests)) != len(tests):
        raise ValueError("SELECTED_TESTS contains duplicate entries.")

    # Bayes/minimum-risk likelihood-ratio threshold:
    # decide H1 when f1(T)/f0(T) > C_FP*P(H0)/(C_FN*P(H1)).
    if FALSE_NEGATIVE_COST == 0:
        cost_threshold = np.inf if FALSE_POSITIVE_COST > 0 else 0.0
    else:
        cost_threshold = (
            FALSE_POSITIVE_COST * P_H0
        ) / (
            FALSE_NEGATIVE_COST * P_H1
        )

    thresholds = {
        "simple_LR": float(SIMPLE_LR_THRESHOLD),
        "minimum_risk_LR": float(cost_threshold),
    }

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = OUTPUT_ROOT / f"run_{run_stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    decisions, metrics, roc_rows, model_rows = [], [], [], []

    for feature, statistic in tests:
        models = model_library[(feature, statistic)]
        # The aggregate table has one row per recording/feature/aggregation.
        available_columns = set(data.columns)
        if statistic not in available_columns:
            raise ValueError(f"Input data has no '{statistic}' column for {feature}.")
        subset = data.loc[
            (data["feature"] == feature) &
            (data["channel_aggregation"] == CHANNEL_AGGREGATION),
            ["group", "recording_id", statistic],
        ].copy()
        if subset["recording_id"].duplicated().any():
            raise ValueError(f"Duplicate recording rows for {feature}/{statistic}.")
        if len(subset) != 199:
            raise ValueError(
                f"Expected 199 recordings for {feature}/{statistic}; found {len(subset)}."
            )
        if set(subset["group"].unique()) != {"healthy", "epileptic"}:
            raise ValueError(f"Unexpected group labels for {feature}/{statistic}.")

        x = subset[statistic].to_numpy(dtype=float)
        y = (subset["group"].to_numpy() == "epileptic").astype(int)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite observations for {feature}/{statistic}.")

        log_lr = log_pdf(x, models["epileptic"]) - log_pdf(x, models["healthy"])
        auc_value = roc_auc_score(y, log_lr)
        fpr, tpr, roc_thresholds = roc_curve(y, log_lr)
        test_name = f"{feature}_{statistic}"

        for fpr_i, tpr_i, threshold_i in zip(fpr, tpr, roc_thresholds):
            roc_rows.append({
                "statistic": test_name,
                "false_positive_rate": fpr_i,
                "detection_rate": tpr_i,
                "log_LR_threshold": threshold_i,
                "AUC": auc_value,
            })

        # Save the BIC-selected model information used for this detector.
        for group in ("healthy", "epileptic"):
            model_rows.append({
                "statistic": test_name,
                "class": group,
                "distribution": models[group][0],
                "parameters": json.dumps(models[group][1]),
            })

        # Evaluate both detector operating points and create one EPS plot for each.
        for detector_name, lr_threshold in thresholds.items():
            if np.isinf(lr_threshold):
                pred = np.zeros_like(y)
            elif lr_threshold == 0:
                pred = np.ones_like(y)
            else:
                pred = (log_lr > np.log(lr_threshold)).astype(int)

            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            detection_rate = tp / (tp + fn) if tp + fn else np.nan
            false_alarm_rate = fp / (fp + tn) if fp + tn else np.nan
            specificity = tn / (tn + fp) if tn + fp else np.nan
            accuracy = (tp + tn) / len(y)
            balanced_accuracy = (detection_rate + specificity) / 2
            total_cost = FALSE_POSITIVE_COST * fp + FALSE_NEGATIVE_COST * fn

            metrics.append({
                "statistic": test_name,
                "detector": detector_name,
                "LR_threshold": lr_threshold,
                "false_positive_cost": FALSE_POSITIVE_COST,
                "false_negative_cost": FALSE_NEGATIVE_COST,
                "P_H0": P_H0, "P_H1": P_H1,
                "TP": tp, "FN": fn, "TN": tn, "FP": fp,
                "detection_rate": detection_rate,
                "false_positive_rate": false_alarm_rate,
                "specificity": specificity,
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
                "total_misclassification_cost": total_cost,
                "empirical_average_cost": total_cost / len(y),
                "ROC_AUC": auc_value,
            })

            for i, row in subset.reset_index(drop=True).iterrows():
                decisions.append({
                    "statistic": test_name,
                    "recording_id": row["recording_id"],
                    "actual_group": row["group"],
                    "feature_value": x[i],
                    "log_LR": log_lr[i],
                    "LR": np.exp(np.clip(log_lr[i], -700, 700)),
                    "detector": detector_name,
                    "LR_threshold": lr_threshold,
                    "predicted_group": "epileptic" if pred[i] else "healthy",
                    "correct": bool(pred[i] == y[i]),
                })

            fig, ax = plt.subplots(figsize=(6.4, 5.2))
            ax.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {auc_value:.4f})")
            ax.plot([0, 1], [0, 1], "--", linewidth=1, label="Chance line")
            ax.scatter(
                false_alarm_rate, detection_rate, s=85, edgecolors="black", zorder=5,
                label=(f"{detector_name}: FPR={false_alarm_rate:.3f}, "
                       f"TPR={detection_rate:.3f}"),
            )
            ax.set(
                xlim=(0, 1), ylim=(0, 1.02),
                xlabel="False-positive rate", ylabel="Detection rate",
                title=f"ROC: {test_name} ({detector_name})",
            )
            ax.grid(True, alpha=0.25)
            ax.legend(loc="lower right")
            fig.tight_layout()
            fig.savefig(out_dir / f"{test_name}_{detector_name}_ROC.eps", format="eps", bbox_inches="tight")
            plt.close(fig)

    pd.DataFrame(decisions).to_csv(out_dir / "recording_decisions.csv", index=False)
    pd.DataFrame(metrics).to_csv(out_dir / "detector_metrics.csv", index=False)
    pd.DataFrame(roc_rows).to_csv(out_dir / "roc_points.csv", index=False)
    pd.DataFrame(model_rows).to_csv(out_dir / "models_used.csv", index=False)

    config = [
        f"run_timestamp={run_stamp}", f"input={INPUT}", f"fit_table={FIT_TABLE}",
        f"channel_aggregation={CHANNEL_AGGREGATION}",
        f"false_positive_cost={FALSE_POSITIVE_COST}",
        f"false_negative_cost={FALSE_NEGATIVE_COST}",
        f"P_H0={P_H0}", f"P_H1={P_H1}",
        f"prior_sum={P_H0 + P_H1}",
        "prior_note=class priors are user-configured target-population probabilities; they do not alter the fitted class-conditional PDFs",
        f"simple_LR_threshold={SIMPLE_LR_THRESHOLD}",
        f"minimum_risk_LR_threshold={cost_threshold}",
        f"number_of_tests={len(tests)}", f"selected_tests={tests}",
        "model_selection=minimum BIC among FIT candidates, separately for healthy and epileptic classes",
        "evaluation_note=same 199 recordings used for PDF fitting and detector application",
    ]
    (out_dir / "run_configuration.txt").write_text("\n".join(config), encoding="utf-8")

    print(f"\nTests processed: {len(tests)}")
    print(f"EPS ROC plots created: {2 * len(tests)}")
    print(pd.DataFrame(metrics).to_string(index=False))
    print(f"\nNew results saved in: {out_dir.resolve()}")
    print("Previous run folders were not modified.")


if __name__ == "__main__":
    main()
