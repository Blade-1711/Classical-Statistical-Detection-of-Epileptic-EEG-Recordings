import mne, glob, re
from collections import Counter, defaultdict

# ---- Paths ----
import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from config import RAW_DIR
BASE = str(RAW_DIR)
HEALTHY_DIR = BASE + r"\healthy"
EPILEPTIC_DIR = BASE + r"\epileptic"

files = glob.glob(HEALTHY_DIR + r"\**\*.edf", recursive=True) + \
        glob.glob(EPILEPTIC_DIR + r"\**\*.edf", recursive=True)

print(len(files), "files found")   # expect 200
assert files, "No EDF files found - check paths"

# ---- Normalise channel names ----
def norm(ch):
    ch = ch.strip().upper()
    ch = re.sub(r"^(EEG|ECG|EMG|EOG)\s+", "", ch)    # drop type prefix
    ch = re.sub(r"[-_ ]?(REF|LE|AVG|A1|A2)$", "", ch) # drop reference suffix
    return ch

# ---- Scan all files ----
counts = Counter()
sets = {}
sfreqs = defaultdict(Counter)
bad_files = []

for f in files:
    try:
        raw = mne.io.read_raw_edf(f, preload=False, verbose=False)
    except Exception as e:
        bad_files.append((f, str(e)))
        continue
    chs = {norm(c) for c in raw.ch_names}
    sets[f] = chs
    counts.update(chs)
    group = "healthy" if "healthy" in f.lower() else "epileptic"
    sfreqs[group][raw.info["sfreq"]] += 1

N = len(sets)
common = set.intersection(*sets.values())

# ---- Results ----
print(f"\n{len(common)} channels common to all {N} files:")
print(sorted(common))

print("\nNear-common channels (in >=90% of files, but not all):")
for ch, n in counts.most_common():
    if 0.9 * N <= n < N:
        lacking = [f.split("\\")[-1] for f, s in sets.items() if ch not in s]
        print(f"  {ch}: {n}/{N}  missing in {lacking[:5]}")

print("\nSampling rates by group:", {g: dict(c) for g, c in sfreqs.items()})

if bad_files:
    print(f"\n{len(bad_files)} files could not be read:")
    for f, e in bad_files:
        print("  ", f, "->", e)