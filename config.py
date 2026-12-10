from pathlib import Path
import json
import re
import mne


# ============================================================
# 1. PROJECT DIRECTORIES
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

import os
# Folder that contains the raw dataset sub-folders healthy/ and epileptic/.
# Set the EEG_RAW_DIR environment variable, or place the data in data/raw/.
RAW_DIR = Path(os.environ.get("EEG_RAW_DIR", PROJECT_DIR / "data" / "raw"))

REPORT_DIR = PROJECT_DIR / "results"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

GROUPS = ["healthy", "epileptic"]


# ============================================================
# 2. STANDARD EEG CHANNELS
# ============================================================

STANDARD_19 = [
    "Fp1", "Fp2",
    "F3", "F4",
    "F7", "F8",
    "Fz",
    "C3", "C4", "Cz",
    "P3", "P4", "Pz",
    "O1", "O2",
    "T3", "T4", "T5", "T6"
]


# ============================================================
# 3. OUTPUT STAGE DIRECTORIES
# ============================================================

DERIVED_DIR = PROJECT_DIR / "derived"

STAGE_DIRS = {
    "crop": DERIVED_DIR / "01_19ch_10min",
    "notch": DERIVED_DIR / "02_notch50",
    "filter": DERIVED_DIR / "03_bandpass_0.5-40",
    "interpolate": DERIVED_DIR / "04_interpolated",
    "avgref": DERIVED_DIR / "05_avgref",
    "resample": DERIVED_DIR / "06_resampled_125Hz",
    "epochs": DERIVED_DIR / "07_epochs",
}

for stage_dir in STAGE_DIRS.values():
    for group in GROUPS:
        (stage_dir / group).mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. CHANNEL NAME NORMALIZATION
# ============================================================

def normalize_channel_name(name):

    name = name.strip()

    # Remove EEG prefix
    name = re.sub(r"^EEG\s*", "", name, flags=re.IGNORECASE)

    # Remove reference suffix
    name = re.sub(
        r"[-\s]*(REF|LE|RE|AVG)$",
        "",
        name,
        flags=re.IGNORECASE
    )

    name = name.strip().upper()

    # Convert older electrode naming conventions
    aliases = {
        "T7": "T3",
        "T8": "T4",
        "P7": "T5",
        "P8": "T6",
    }

    name = aliases.get(name, name)

    # Standard capitalization
    return {
        ch.upper(): ch for ch in STANDARD_19
    }.get(name, name)


# ============================================================
# 5. LOAD AND SELECT THE 19 EEG CHANNELS
# ============================================================

def load_19_channels(filepath,preload=True):

    raw = mne.io.read_raw_edf(
        filepath,
        preload=preload,
        verbose="ERROR"
    )

    rename_map = {}

    for original_name in raw.ch_names:

        normalized_name = normalize_channel_name(original_name)

        if normalized_name in STANDARD_19:
            rename_map[original_name] = normalized_name

    raw.rename_channels(rename_map)

    # Detect duplicate electrode names after normalization
    selected = [
        ch for ch in STANDARD_19
        if ch in raw.ch_names
    ]

    if len(selected) != 19:
        missing = sorted(set(STANDARD_19) - set(selected))

        raise ValueError(
            f"{filepath.name}: Missing EEG channels: {missing}"
        )

    # Retain only the standard 19 EEG channels
    raw.pick(selected)

    # Ensure all selected channels are treated as EEG
    channel_types = {
        ch: "eeg" for ch in selected
    }

    raw.set_channel_types(channel_types)

    return raw


# ============================================================
# 6. SAVE INTERMEDIATE PROCESSING STAGES
# ============================================================

def save_stage(raw, stage, group, filename):

    if stage not in STAGE_DIRS:
        raise ValueError(f"Unknown processing stage: {stage}")

    output_dir = STAGE_DIRS[stage] / group
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{filename}_raw.fif"

    raw.save(
        output_path,
        overwrite=True,
        verbose="ERROR"
    )

    return output_path


# ============================================================
# 7. SAVE PROCESSING SETTINGS
# ============================================================

def write_settings(name, settings):

    settings_file = REPORT_DIR / "processing_settings.json"

    if settings_file.exists():
        with open(settings_file, "r", encoding="utf-8") as file:
            all_settings = json.load(file)
    else:
        all_settings = {}

    all_settings[name] = settings

    with open(settings_file, "w", encoding="utf-8") as file:
        json.dump(
            all_settings,
            file,
            indent=4,
            default=str
        )