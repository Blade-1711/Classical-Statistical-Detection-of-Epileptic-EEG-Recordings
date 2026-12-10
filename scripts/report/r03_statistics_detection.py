"""
Report analysis 3 - group statistics, held-out (cross-validated) detection,
and confound checks.

Everything here works on recording-level observations (one number per
recording), never on epochs, so each recording counts once.

Parts
  1. Group comparison of all 160 feature-statistic pairs
     (Mann-Whitney U, AUC, Benjamini-Hochberg FDR, effect size).
  2. In-sample replication of the reported final detector
     (theta-power q90, minimum-BIC PDFs, minimum-risk LR, eta = 0.5),
     with bootstrap / Wilson confidence intervals.
  3. Repeated stratified 5-fold cross-validation (20 repeats):
       a) fixed statistic, PDFs re-fitted inside each training fold;
       b) nested: the statistic itself is also chosen inside each training fold.
     Three threshold rules: simple LR (eta=1), minimum-risk (eta=0.5),
     Neyman-Pearson (training P_FA <= 0.10).
  4. Confound checks: sampling rate (125 Hz-only subset) and recording
     length (fixed 1-21 min window from r01_window_features.py).
  5. Threshold / prior-cost sweep.

Run from the project root:  python scripts/report/r03_statistics_detection.py
"""
import sys
import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdf_estimation import fit_one, candidate_names  # noqa: E402  (my PDF code)
from style import apply_style, C_H, C_E, C_3, INK, INK2, savefig  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "report"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
RNG_SEED = 2026
N_REPEATS, N_FOLDS = 20, 5
STATS8 = ["mean", "std", "median", "iqr", "q90", "q95", "min", "max"]
FINAL = ("theta_power_uV2", "q90")
ETA_RISK = 0.5            # C_FP = 0.5, C_FN = 1, P(H0) = P(H1) = 0.5
ETA_SIMPLE = 1.0
NP_ALPHA = 0.10
NICE = {
    "mean_uV": "Mean", "variance_uV2": "Variance", "std_uV": "Std. dev.", "rms_uV": "RMS",
    "skewness": "Skewness", "excess_kurtosis": "Excess kurtosis",
    "peak_to_peak_uV": "Peak-to-peak", "line_length_uV": "Line length",
    "hjorth_mobility": "Hjorth mobility", "hjorth_complexity": "Hjorth complexity",
    "total_power_0p5_40_uV2": "Total power", "delta_power_uV2": "δ power",
    "delta_relative_power": "Rel. δ power", "theta_power_uV2": "θ power",
    "theta_relative_power": "Rel. θ power", "alpha_power_uV2": "α power",
    "alpha_relative_power": "Rel. α power", "beta_power_uV2": "β power",
    "beta_relative_power": "Rel. β power", "spectral_entropy": "Spectral entropy",
}
AMPLITUDE_FREE = {"skewness", "excess_kurtosis", "hjorth_mobility", "hjorth_complexity",
                  "delta_relative_power", "theta_relative_power", "alpha_relative_power",
                  "beta_relative_power", "spectral_entropy"}


# ----------------------------------------------------------------- data
def load_wide(path, value_cols=STATS8):
    d = pd.read_csv(path)
    if "channel_aggregation" in d.columns:
        d = d[d.channel_aggregation == "median"]
    d["recording_id"] = d.recording_id.str.replace("_preprocessed", "", regex=False)
    w = d.pivot_table(index=["recording_id", "group"], columns="feature", values=value_cols)
    w.columns = [f"{f}__{s}" for s, f in w.columns]
    w = w.reset_index().set_index("recording_id")
    return w


def load_meta():
    log = pd.read_csv(ROOT / "results" / "full_preprocessing_log.csv")
    log = log[log.status == "SUCCESS"].copy()
    log["recording_id"] = log.file.str.replace(".edf", "", regex=False)
    log = log.set_index("recording_id")
    return log[["original_sampling_rate", "original_duration_s"]]


# ----------------------------------------------------------- PDF + LR
def fit_best(x, feature, statistic):
    best = None
    for fam in candidate_names(feature, statistic, x):
        if fam == "kde":
            continue
        try:
            r = fit_one(np.asarray(x, float), fam)
        except Exception:
            continue
        if np.isfinite(r["bic"]) and (best is None or r["bic"] < best["bic"]):
            best = r
    if best is None:
        raise RuntimeError(f"no fit for {feature} {statistic}")
    return best


def logpdf(model, x):
    v = model["dist"].logpdf(np.asarray(x, float), *model["fitted_params"])
    return np.where(np.isfinite(v), v, -700.0)


def log_lr(m0, m1, x):
    return logpdf(m1, x) - logpdf(m0, x)


def split_name(col):
    f, s = col.split("__")
    return f, s


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def boot_auc(y, s, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    out = []
    for _ in range(n):
        b = np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]
        out.append(roc_auc_score(y[b], s[b]))
    return np.percentile(out, [2.5, 97.5])


def confusion(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return tp, fn, tn, fp


# --------------------------------------------------- part 1: comparison
def group_comparison(w, label):
    y = (w.group == "epileptic").to_numpy().astype(int)
    rows = []
    for col in [c for c in w.columns if "__" in c]:
        x = w[col].to_numpy(float)
        x0, x1 = x[y == 0], x[y == 1]
        u, p = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        auc = u / (len(x0) * len(x1))
        f, s = split_name(col)
        if np.all(x > 0):
            lx0, lx1 = np.log(x0), np.log(x1)
        else:
            lx0, lx1 = x0, x1
        sp = np.sqrt(((len(lx0) - 1) * lx0.var(ddof=1) + (len(lx1) - 1) * lx1.var(ddof=1))
                     / (len(lx0) + len(lx1) - 2))
        d = (lx1.mean() - lx0.mean()) / sp if sp > 0 else np.nan
        rows.append({"feature": f, "statistic": s, "median_healthy": np.median(x0),
                     "median_epileptic": np.median(x1), "AUC": auc, "abs_AUC_dev": abs(auc - .5),
                     "cohens_d_log": d, "p_MWU": p, "amplitude_free": f in AMPLITUDE_FREE})
    t = pd.DataFrame(rows)
    t["q_BH"] = stats.false_discovery_control(t.p_MWU, method="bh")
    t["bonferroni_sig"] = t.p_MWU < 0.05 / len(t)
    t = t.sort_values("abs_AUC_dev", ascending=False)
    t.to_csv(OUT / f"group_comparison_{label}.csv", index=False)
    return t


# ------------------------------------------------------ part 3: CV
def cv_detector(w, cols_fixed=None, nested_pool=None, seed=RNG_SEED, repeats=N_REPEATS):
    """Return per-repeat metrics and out-of-fold scores.

    cols_fixed : str  -> one statistic, PDFs refit per fold.
    nested_pool: list -> choose best |AUC-0.5| statistic inside each training fold.
    """
    y = (w.group == "epileptic").to_numpy().astype(int)
    rng = np.random.default_rng(seed)
    per_rep, oof_all, chosen = [], [], []
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    for r in range(repeats):
        f0 = np.array_split(rng.permutation(idx0), N_FOLDS)
        f1 = np.array_split(rng.permutation(idx1), N_FOLDS)
        score = np.full(len(y), np.nan)
        pred = {k: np.zeros(len(y), int) for k in ("simple", "risk", "np")}
        for k in range(N_FOLDS):
            te = np.r_[f0[k], f1[k]]
            tr = np.setdiff1d(np.arange(len(y)), te)
            if nested_pool is not None:
                ytr = y[tr]
                best_col, best_dev = None, -1
                for col in nested_pool:
                    xt = w[col].to_numpy(float)[tr]
                    dev = abs(roc_auc_score(ytr, xt) - .5)
                    if dev > best_dev:
                        best_col, best_dev = col, dev
                col = best_col
                chosen.append(col)
            else:
                col = cols_fixed
            f, s = split_name(col)
            x = w[col].to_numpy(float)
            m0 = fit_best(x[tr][y[tr] == 0], f, s)
            m1 = fit_best(x[tr][y[tr] == 1], f, s)
            s_te = log_lr(m0, m1, x[te])
            s_tr0 = log_lr(m0, m1, x[tr][y[tr] == 0])
            np_thr = np.quantile(s_tr0, 1 - NP_ALPHA)
            score[te] = s_te
            pred["simple"][te] = (s_te > np.log(ETA_SIMPLE)).astype(int)
            pred["risk"][te] = (s_te > np.log(ETA_RISK)).astype(int)
            pred["np"][te] = (s_te > np_thr).astype(int)
        row = {"repeat": r, "AUC": roc_auc_score(y, score)}
        for rule, p in pred.items():
            tp, fn, tn, fp = confusion(y, p)
            row.update({f"{rule}_TP": tp, f"{rule}_FN": fn, f"{rule}_TN": tn, f"{rule}_FP": fp,
                        f"{rule}_PD": tp / (tp + fn), f"{rule}_PFA": fp / (fp + tn),
                        f"{rule}_ACC": (tp + tn) / len(y)})
        per_rep.append(row)
        oof_all.append(score)
    return pd.DataFrame(per_rep), np.array(oof_all), chosen, y


def summarise_cv(df, name):
    out = {"analysis": name, "AUC_mean": df.AUC.mean(),
           "AUC_lo": df.AUC.quantile(.025), "AUC_hi": df.AUC.quantile(.975)}
    for rule in ("simple", "risk", "np"):
        for m in ("PD", "PFA", "ACC"):
            out[f"{rule}_{m}"] = df[f"{rule}_{m}"].mean()
        out[f"{rule}_TP"] = df[f"{rule}_TP"].mean(); out[f"{rule}_FN"] = df[f"{rule}_FN"].mean()
        out[f"{rule}_TN"] = df[f"{rule}_TN"].mean(); out[f"{rule}_FP"] = df[f"{rule}_FP"].mean()
    return out


# ------------------------------------------------------------- figures
def fig_cohort(meta, w):
    m = meta.loc[w.index].copy()
    m["group"] = w.group
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    bins = np.logspace(np.log10(2), np.log10(1600), 30)
    for g, c in (("healthy", C_H), ("epileptic", C_E)):
        v = m[m.group == g].original_duration_s / 60
        ax.hist(v, bins=bins, histtype="step", lw=1.4, color=c,
                label=f"{g.capitalize()} (median {v.median():.0f} min)")
    ax.set_xscale("log"); ax.set_xlabel("Recording duration (min, log scale)")
    ax.set_ylabel("Recordings"); ax.legend(loc="upper right")
    ax = axes[1]
    ct = pd.crosstab(m.original_sampling_rate.astype(int), m.group)[["healthy", "epileptic"]]
    xs = np.arange(len(ct)); bw = 0.38
    ax.bar(xs - bw / 2 - 0.01, ct.healthy, bw, color=C_H, label="Healthy")
    ax.bar(xs + bw / 2 + 0.01, ct.epileptic, bw, color=C_E, label="Epileptic")
    for i, (h, e) in enumerate(ct.values):
        ax.text(i - bw / 2, h + 1.5, str(h), ha="center", fontsize=6.5)
        ax.text(i + bw / 2, e + 1.5, str(e), ha="center", fontsize=6.5)
    ax.set_xticks(xs, [str(v) for v in ct.index]); ax.set_xlabel("Original sampling rate (Hz)")
    ax.set_ylabel("Recordings"); ax.legend(loc="upper right"); ax.grid(axis="x", visible=False)
    savefig(fig, FIG / "fig_cohort")


def fig_ranking(t, t_win):
    top = t.drop_duplicates("feature").head(14).iloc[::-1]  # best statistic per feature
    fig, ax = plt.subplots(figsize=(3.4, 3.3))
    win = t_win.set_index(["feature", "statistic"]).AUC
    ys = np.arange(len(top))
    for i, r in enumerate(top.itertuples()):
        a_w = win.get((r.feature, r.statistic), np.nan)
        ax.plot([r.AUC, a_w], [i, i], color="#cccccc", lw=1, zorder=1)
    ax.scatter(top.AUC, ys, s=22, color=C_E, zorder=3, label="Whole recording", edgecolor="white", lw=0.6)
    ax.scatter([win.get((f, s), np.nan) for f, s in zip(top.feature, top.statistic)], ys, s=22,
               marker="D", color=C_H, zorder=3, label="Fixed 1–21 min window", edgecolor="white", lw=0.6)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(ys, [f"{NICE[f]} ({s})" + ("*" if f in AMPLITUDE_FREE else "")
                       for f, s in zip(top.feature, top.statistic)])
    ax.set_xlabel("AUC = P(epileptic value > healthy value)")
    ax.set_xlim(0.25, 0.85)
    ax.legend(loc="upper left", fontsize=6.3)
    savefig(fig, FIG / "fig_auc_ranking")


def fig_corr(w, t):
    cols = [f"{r.feature}__{r.statistic}" for r in t.drop_duplicates("feature").head(10).itertuples()]
    c = w[cols].rank().corr().to_numpy()
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    im = ax.imshow(c, cmap=cmap, vmin=-1, vmax=1)
    labs = [f"{NICE[split_name(x)[0]]} ({split_name(x)[1]})" for x in cols]
    ax.set_xticks(range(len(cols)), labs, rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(cols)), labs, fontsize=6)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c[i, j]:.1f}", ha="center", va="center", fontsize=5,
                    color=INK)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6)
    cb.set_label("Spearman ρ", fontsize=7)
    savefig(fig, FIG / "fig_corr")


def fig_final_pdf(x, y, m0, m1):
    grid = np.logspace(np.log10(x.min() * 0.7), np.log10(x.max() * 1.3), 600)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    ax = axes[0]
    bins = np.logspace(np.log10(x.min() * 0.9), np.log10(x.max() * 1.1), 25)
    # density of log10(T): f_log(u) = f(t) * t * ln10
    for g, c, m, lab in ((0, C_H, m0, "Healthy"), (1, C_E, m1, "Epileptic")):
        ax.hist(x[y == g], bins=bins, density=False, histtype="step", color=c, lw=1.0,
                weights=np.full((y == g).sum(), 1 / ((y == g).sum() * np.diff(np.log10(bins)).mean())))
        ax.plot(grid, np.exp(logpdf(m, grid)) * grid * np.log(10), color=c, lw=1.6,
                label=f"{lab}: {m['family']}")
    ax.set_xscale("log"); ax.set_xlabel("θ-power q90, T (µV², log scale)")
    ax.set_ylabel("Density of log$_{10}$T"); ax.legend(loc="upper right", fontsize=6)
    ax.set_title("Fitted class-conditional PDFs", fontsize=8)
    ax = axes[1]
    llr = log_lr(m0, m1, grid)
    ax.plot(grid, llr, color=INK, lw=1.4)
    ax.axhline(np.log(ETA_RISK), color=C_3, lw=1, ls="--", label="ln η = ln 0.5 (min-risk)")
    ax.axhline(0, color=INK2, lw=0.8, ls=":", label="ln η = 0 (simple LR)")
    cross = grid[np.where(np.diff(np.sign(llr - np.log(ETA_RISK))))[0]]
    for cx in cross:
        ax.axvline(cx, color=C_3, lw=0.6, alpha=0.7)
    ax.set_xscale("log"); ax.set_ylim(-3, 4)
    ax.set_xlabel("θ-power q90, T (µV², log scale)"); ax.set_ylabel("ln Λ(T)")
    ax.set_title("Log-likelihood ratio", fontsize=8); ax.legend(loc="lower right", fontsize=6)
    ax = axes[2]
    for g, c, m in ((0, C_H, m0), (1, C_E, m1)):
        xs = np.sort(x[y == g]); n = len(xs)
        pp = (np.arange(1, n + 1) - 0.5) / n
        th = m["dist"].ppf(pp, *m["fitted_params"])
        ax.scatter(np.log10(th), np.log10(xs), s=6, color=c, alpha=0.8, lw=0,
                   label="Healthy" if g == 0 else "Epileptic")
    lim = [np.log10(x.min()) - .2, np.log10(x.max()) + .2]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("Fitted quantile (log$_{10}$ µV²)"); ax.set_ylabel("Observed (log$_{10}$ µV²)")
    ax.set_title("Q–Q plot vs fitted lognormal", fontsize=8); ax.legend(loc="upper left", fontsize=6)
    savefig(fig, FIG / "fig_final_pdf_lr")
    return cross


def fig_sweep(s, y):
    etas = np.logspace(-2, 2, 400)
    pd_ = [(s[y == 1] > np.log(e)).mean() for e in etas]
    pf_ = [(s[y == 0] > np.log(e)).mean() for e in etas]
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.plot(etas, pd_, color=C_E, label="$P_D$ (detection rate)")
    ax.plot(etas, pf_, color=C_H, label="$P_{FA}$ (false-alarm rate)")
    runs = {"R2": 0.5, "R5": 0.9, "R3": 4.5, "R1": 6.75, "R4": 8.1}
    ypos = {"R2": 1.03, "R5": 1.03, "R3": 1.03, "R1": 1.10, "R4": 1.03}
    for name, e in runs.items():
        ax.axvline(e, color="#bbbbbb", lw=0.6, zorder=0)
        ax.text(e * (1.12 if name == "R4" else (0.92 if name == "R1" else 1)), ypos[name], name,
                ha="center", fontsize=6, color=INK2)
    ax.axvline(1, color=INK2, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_ylim(0, 1.15)
    ax.set_xlabel("Likelihood-ratio threshold η (log scale)"); ax.set_ylabel("Rate")
    ax.legend(loc="lower left", fontsize=6.5)
    savefig(fig, FIG / "fig_threshold_sweep")


def fig_roc(y, s_in, oof_fixed, oof_nested):
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    grid = np.linspace(0, 1, 201)

    def band(oof, color, label, ls):
        tprs = []
        for sc in oof:
            f, t, _ = roc_curve(y, sc)
            tprs.append(np.interp(grid, f, t))
        tprs = np.array(tprs)
        ax.fill_between(grid, np.percentile(tprs, 2.5, 0), np.percentile(tprs, 97.5, 0),
                        color=color, alpha=0.15, lw=0)
        ax.plot(grid, tprs.mean(0), color=color, lw=1.4, ls=ls, label=label)
    f, t, _ = roc_curve(y, s_in)
    ax.plot(f, t, color=INK, lw=1.2, label=f"In-sample (AUC {roc_auc_score(y, s_in):.3f})")
    band(oof_fixed, C_E, f"5-fold CV, θ q90 fixed (AUC {np.mean([roc_auc_score(y, o) for o in oof_fixed]):.3f})", "-")
    band(oof_nested, C_H, f"5-fold CV, nested choice (AUC {np.mean([roc_auc_score(y, o) for o in oof_nested]):.3f})", "--")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=":")
    ax.set_xlabel("False-alarm rate $P_{FA}$"); ax.set_ylabel("Detection rate $P_D$")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.legend(loc="lower right", fontsize=5.8)
    savefig(fig, FIG / "fig_roc_cv")


def fig_confounds(w, meta, wwin, auc_rows):
    m = meta.loc[w.index]
    col = "theta_power_uV2__q90"
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    rates = [125, 200, 250, 256, 500]
    rng = np.random.default_rng(0)
    for i, sr in enumerate(rates):
        for g, c, off in (("healthy", C_H, -0.17), ("epileptic", C_E, 0.17)):
            v = w.loc[(m.original_sampling_rate == sr).to_numpy() & (w.group == g).to_numpy(), col]
            if len(v):
                ax.scatter(i + off + rng.uniform(-.07, .07, len(v)), v, s=5, color=c, alpha=0.75, lw=0)
                ax.plot([i + off - .12, i + off + .12], [v.median()] * 2, color=INK, lw=1)
    ax.set_yscale("log"); ax.set_xticks(range(5), [str(r) for r in rates])
    ax.set_xlabel("Original sampling rate (Hz)"); ax.set_ylabel("θ-power q90 (µV²)")
    ax.scatter([], [], color=C_H, s=8, label="Healthy"); ax.scatter([], [], color=C_E, s=8, label="Epileptic")
    ax.legend(loc="upper left", fontsize=6); ax.grid(axis="x", visible=False)
    ax = axes[1]
    dur = m.original_duration_s / 60
    for g, c in (("healthy", C_H), ("epileptic", C_E)):
        sel = (w.group == g).to_numpy()
        ax.scatter(dur[sel], w.loc[sel, col], s=5, color=c, alpha=0.75, lw=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Recording duration (min)"); ax.set_ylabel("θ-power q90 (µV²)")
    ax = axes[2]
    labels = [r[0] for r in auc_rows]; vals = [r[1] for r in auc_rows]
    lo = [r[1] - r[2] for r in auc_rows]; hi = [r[3] - r[1] for r in auc_rows]
    ys = np.arange(len(labels))[::-1]
    ax.errorbar(vals, ys, xerr=[lo, hi], fmt="o", color=C_E, ms=4, lw=1, capsize=2)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(ys, labels, fontsize=6.2); ax.set_xlim(0.4, 0.95)
    ax.set_xlabel("Cross-validated AUC (95% range)")
    savefig(fig, FIG / "fig_confounds")


def fig_confusion(cm_in, cm_cv):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.7))
    for ax, (tp, fn, tn, fp), title in ((axes[0], cm_in, "In-sample"), (axes[1], cm_cv, "5-fold CV (mean)")):
        mat = np.array([[tn, fp], [fn, tp]], float)
        rowp = mat / mat.sum(1, keepdims=True)
        ax.imshow(rowp, cmap=LinearSegmentedColormap.from_list("s", ["#ffffff", "#bcd7f6", "#7fb0ec"]),
                  vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                txt = f"{mat[i, j]:.0f}" if title == "In-sample" else f"{mat[i, j]:.1f}"
                ax.text(j, i, f"{txt}\n({100 * rowp[i, j]:.0f}%)", ha="center", va="center", fontsize=6.5,
                        color=INK)
        ax.set_xticks([0, 1], ["Decide H0", "Decide H1"], fontsize=6)
        ax.set_yticks([0, 1], ["True H0", "True H1"], fontsize=6)
        ax.set_title(title, fontsize=7); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    savefig(fig, FIG / "fig_confusion")


# ---------------------------------------------------------------- main
def main():
    apply_style()
    res = {}
    w = load_wide(ROOT / "results/pdf_estimation/approach_B_whole_recording/aggregated_recording_data.csv")
    meta = load_meta()
    wwin = load_wide(OUT / "window_recording_features.csv")
    wwin = wwin.loc[w.index]
    assert len(w) == 199
    y = (w.group == "epileptic").to_numpy().astype(int)
    pool = [c for c in w.columns if "__" in c]
    col = "__".join(FINAL)

    # ---- part 1
    t = group_comparison(w, "whole_recording")
    t_win = group_comparison(wwin, "window_1_21min")
    sel125 = (meta.loc[w.index].original_sampling_rate == 125).to_numpy()
    t125 = group_comparison(w[sel125], "whole_recording_125Hz")
    for name, tt in (("whole", t), ("window", t_win), ("125Hz", t125)):
        res[f"n_sig_fdr_{name}"] = int((tt.q_BH < 0.05).sum())
        res[f"n_sig_bonf_{name}"] = int(tt.bonferroni_sig.sum())
    fig_ranking(t, t_win)
    fig_corr(w, t)
    fig_cohort(meta, w)

    # ---- part 2: in-sample replication
    x = w[col].to_numpy(float)
    m0 = fit_best(x[y == 0], *FINAL); m1 = fit_best(x[y == 1], *FINAL)
    s_in = log_lr(m0, m1, x)
    auc_in = roc_auc_score(y, s_in)
    cm_in = confusion(y, (s_in > np.log(ETA_RISK)).astype(int))
    res.update({"insample_auc": auc_in, "insample_auc_ci": boot_auc(y, s_in).tolist(),
                "insample_cm_risk": cm_in,
                "insample_cm_simple": confusion(y, (s_in > 0).astype(int)),
                "model_H0": [m0["family"], list(m0["fitted_params"])],
                "model_H1": [m1["family"], list(m1["fitted_params"])],
                "PD_wilson": wilson(cm_in[0], 100), "PFA_wilson": wilson(cm_in[3], 99)})
    cross = fig_final_pdf(x, y, m0, m1)
    res["decision_boundaries_uV2"] = cross.tolist()
    fig_sweep(s_in, y)

    # ---- part 3: CV
    summaries = []
    df_fix, oof_fix, _, _ = cv_detector(w, cols_fixed=col)
    summaries.append(summarise_cv(df_fix, "CV fixed theta q90 (whole recording)"))
    df_nest, oof_nest, chosen, _ = cv_detector(w, nested_pool=pool)
    summaries.append(summarise_cv(df_nest, "CV nested selection over 160 (whole recording)"))
    res["nested_choice_counts"] = pd.Series(chosen).value_counts().head(8).to_dict()
    for other in ["peak_to_peak_uV__median", "std_uV__median", "theta_power_uV2__iqr",
                  "theta_relative_power__median", "delta_relative_power__median",
                  "alpha_relative_power__median", "spectral_entropy__median"]:
        d, _, _, _ = cv_detector(w, cols_fixed=other, repeats=10)
        summaries.append(summarise_cv(d, f"CV fixed {other} (whole recording)"))
    fig_roc(y, s_in, oof_fix, oof_nest)
    cm_cv = tuple(df_fix[[f"risk_{k}" for k in ("TP", "FN", "TN", "FP")]].mean().to_numpy())
    fig_confusion(cm_in, cm_cv)

    # ---- part 4: confounds
    d_win, _, _, _ = cv_detector(wwin, cols_fixed=col)
    summaries.append(summarise_cv(d_win, "CV fixed theta q90 (1-21 min window)"))
    w125 = w[sel125]; wwin125 = wwin[sel125]
    d125, _, _, _ = cv_detector(w125, cols_fixed=col)
    summaries.append(summarise_cv(d125, "CV fixed theta q90 (125 Hz only, whole)"))
    d125w, _, _, _ = cv_detector(wwin125, cols_fixed=col)
    summaries.append(summarise_cv(d125w, "CV fixed theta q90 (125 Hz only, window)"))
    dn125w, _, ch2, _ = cv_detector(wwin125, nested_pool=pool)
    summaries.append(summarise_cv(dn125w, "CV nested selection (125 Hz only, window)"))
    res["nested_choice_counts_125w"] = pd.Series(ch2).value_counts().head(8).to_dict()
    res["n_125"] = {"healthy": int((w125.group == "healthy").sum()),
                    "epileptic": int((w125.group == "epileptic").sum())}
    m = meta.loc[w.index]
    epi = (w.group == "epileptic").to_numpy()
    rho, prho = stats.spearmanr(m.original_duration_s[epi], w.loc[epi, col])
    res["spearman_duration_theta_q90_epileptic"] = [rho, prho]
    rho_all, p_all = stats.spearmanr(m.original_duration_s, w[col])
    res["spearman_duration_theta_q90_all"] = [rho_all, p_all]
    S = pd.DataFrame(summaries)
    S.to_csv(OUT / "cv_summary.csv", index=False)
    get = lambda name: S.set_index("analysis").loc[name]
    auc_rows = []
    for lab, name in (("All, whole recording", "CV fixed theta q90 (whole recording)"),
                      ("All, 1–21 min window", "CV fixed theta q90 (1-21 min window)"),
                      ("125 Hz only, whole", "CV fixed theta q90 (125 Hz only, whole)"),
                      ("125 Hz only, window", "CV fixed theta q90 (125 Hz only, window)"),
                      ("Nested, all, whole", "CV nested selection over 160 (whole recording)"),
                      ("Nested, 125 Hz, window", "CV nested selection (125 Hz only, window)")):
        g = get(name); auc_rows.append((lab, g.AUC_mean, g.AUC_lo, g.AUC_hi))
    fig_confounds(w, meta, wwin, auc_rows)

    # within-rate in-sample AUC of the raw statistic for the record
    res["raw_auc_theta_q90"] = {"all": roc_auc_score(y, x),
                                "125Hz": roc_auc_score(y[sel125], x[sel125]),
                                "window_all": roc_auc_score(y, wwin[col]),
                                "window_125": roc_auc_score(y[sel125], wwin[col][sel125])}
    # epoch quality flags by group
    q = pd.read_csv(ROOT / "results/epoch_log.csv")
    res["quality_flags"] = q.groupby("group")[["n_epochs", "n_flagged_high"]].sum().to_dict()
    with open(OUT / "report_numbers.json", "w") as fh:
        json.dump(res, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res, indent=1, default=str))
    print(S.round(3).to_string())
    print(t.head(15).round(4).to_string())


if __name__ == "__main__":
    main()
