"""
Report analysis 2 - signal-level figures.

  (a) Raw vs preprocessed EEG traces for one healthy and one epileptic
      recording (both originally 125 Hz, both ~25 min long).
  (b) Magnitude response of the preprocessing filters (MNE default FIR
      band-pass 0.5-40 Hz + 50 Hz notch) at 125 Hz.
  (c) Welch PSD for every recording over the same 1-21 min window,
      median across the 19 channels; class median and IQR are plotted.

Run from the project root:  python scripts/report/r02_signal_figures.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from scipy.signal import welch, freqz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from config import RAW_DIR, load_19_channels  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import apply_style, C_H, C_E, savefig  # noqa: E402

mne.set_log_level("ERROR")
PRE_DIR = ROOT / "derived" / "full_preprocessed"
OUT = ROOT / "results" / "report"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def pick_examples():
    """Pick, per group, the median-duration recording originally sampled at
    125 Hz (no hard-coded recording identifiers)."""
    log = pd.read_csv(ROOT / "results" / "full_preprocessing_log.csv")
    log = log[(log.status == "SUCCESS") & (log.original_sampling_rate == 125)]
    out = {}
    for group in ("healthy", "epileptic"):
        s = log[log.group == group].sort_values("original_duration_s")
        out[group] = s.file.iloc[len(s) // 2].replace(".edf", "")
    return out


EXAMPLES = pick_examples()
SHOW_CH = ["Fp1", "F3", "C3", "P3", "O1", "T3", "T5", "Cz"]
T0, DUR = 300.0, 10.0


def trace_figure():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    for col, (group, rec) in enumerate(EXAMPLES.items()):
        raw = load_19_channels(RAW_DIR / group / f"{rec}.edf", preload=True)
        raw.crop(T0, T0 + DUR)
        pre = mne.io.read_raw_fif(PRE_DIR / group / f"{rec}_preprocessed_raw.fif", preload=False)
        pre.crop(T0, T0 + DUR).load_data()
        for row, (r, label) in enumerate([(raw, "raw (EDF reference)"), (pre, "preprocessed")]):
            ax = axes[row, col]
            data = r.get_data(picks=SHOW_CH) * 1e6
            t = r.times
            spacing = 120.0
            for k, ch in enumerate(SHOW_CH):
                ax.plot(t, data[k] - np.median(data[k]) - k * spacing, lw=0.5,
                        color=C_H if group == "healthy" else C_E)
            ax.set_yticks([-k * spacing for k in range(len(SHOW_CH))])
            ax.set_yticklabels(SHOW_CH if col == 0 else [])
            ax.set_ylim(-(len(SHOW_CH) - 0.3) * spacing, spacing * 0.8)
            ax.set_title(f"{group.capitalize()} example, {label}", fontsize=8)
            ax.grid(False)
            if row == 1:
                ax.set_xlabel("Time within the 10 s window (s)")
    axes[0, 0].plot([0.3, 0.3], [40, 140], color="k", lw=1.2)
    axes[0, 0].text(0.45, 60, "100 µV", fontsize=6.5)
    savefig(fig, FIG / "fig_traces")


def filter_figure():
    sf = 125.0
    # Exact responses of the MNE calls used in preprocess_v2.py, measured
    # by filtering a unit impulse with the same functions and defaults.
    h_bp = mne.filter.create_filter(None, sf, l_freq=0.5, h_freq=40.0, verbose=False)
    n = 2 ** 15
    imp = np.zeros(n)
    imp[n // 2] = 1.0
    h_notch = mne.filter.notch_filter(imp, sf, freqs=[50.0], verbose=False)
    w, H1 = freqz(h_bp, worN=2 ** 15, fs=sf)
    _, H2 = freqz(h_notch, worN=2 ** 15, fs=sf)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    db = lambda h: 20 * np.log10(np.maximum(np.abs(h), 1e-8))
    ax.plot(w, db(H1), color=C_H, lw=1.4, label="band-pass 0.5–40 Hz")
    ax.plot(w, db(H1 * H2), color="#191919", lw=1.0, ls="--", label="band-pass + 50 Hz notch")
    ax.set_xlim(0, sf / 2)
    ax.set_ylim(-90, 5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.legend(loc="lower left", fontsize=6.5)
    savefig(fig, FIG / "fig_filter_response")
    return len(h_bp)


def psd_figure():
    rows = []
    for group in ("healthy", "epileptic"):
        for f in sorted((PRE_DIR / group).glob("*_preprocessed_raw.fif")):
            r = mne.io.read_raw_fif(f, preload=False)
            tmax = min(1260.0, r.times[-1])
            tmin = 60.0 if r.times[-1] > 180 else 0.0
            x = r.copy().crop(tmin, tmax).get_data() * 1e6
            fr, p = welch(x, fs=125.0, window="hann", nperseg=500, noverlap=250,
                          detrend="constant", axis=-1)
            psd = np.median(p, axis=0)
            rows.append(pd.DataFrame({"group": group,
                                      "recording_id": f.name.replace("_preprocessed_raw.fif", ""),
                                      "freq_hz": fr, "psd_uV2_per_Hz": psd}))
            print("psd", group, f.name, flush=True)
            r.close()
    df = pd.concat(rows)
    df.to_csv(OUT / "psd_window_per_recording.csv.gz", index=False, compression="gzip",
              float_format="%.6g")
    plot_psd(df)


def plot_psd(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, norm in zip(axes, [False, True]):
        for group, col in (("healthy", C_H), ("epileptic", C_E)):
            sub = df[df.group == group].pivot(index="recording_id", columns="freq_hz",
                                              values="psd_uV2_per_Hz")
            sub = sub.loc[:, (sub.columns >= 0.5) & (sub.columns <= 45)]
            if norm:
                band = (sub.columns >= 0.5) & (sub.columns <= 40)
                sub = sub.div(np.trapezoid(sub.loc[:, band], sub.columns[band], axis=1), axis=0)
            q = sub.quantile([.25, .5, .75])
            ax.fill_between(sub.columns, q.loc[.25], q.loc[.75], color=col, alpha=0.18, lw=0)
            ax.plot(sub.columns, q.loc[.5], color=col, lw=1.4,
                    label=f"{group.capitalize()} (n={len(sub)})")
        ax.set_yscale("log")
        ax.set_xlim(0.5, 45)
        for edge in (4, 8, 13, 30):
            ax.axvline(edge, color="#bbbbbb", lw=0.6, zorder=0)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Normalised PSD (1/Hz)" if norm else "PSD (µV²/Hz)")
        ax.set_title("Relative (divided by 0.5–40 Hz power)" if norm else "Absolute", fontsize=8)
    axes[0].legend(loc="lower left", fontsize=6.5)
    for x, name in ((2, "δ"), (6, "θ"), (10.5, "α"), (21, "β")):
        axes[0].text(x, axes[0].get_ylim()[1] * 0.5, name, ha="center", fontsize=7, color="#666666")
    savefig(fig, FIG / "fig_psd")


if __name__ == "__main__":
    apply_style()
    if "--plot-only" in sys.argv:
        plot_psd(pd.read_csv(OUT / "psd_window_per_recording.csv.gz"))
    else:
        trace_figure()
        n = filter_figure()
        print("FIR band-pass length:", n)
        psd_figure()
