import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

audit_file = PROJECT_DIR / "results" / "channel_audit.csv"
df = pd.read_csv(audit_file)

# Only consider recordings that passed the channel audit
df = df[df["status"] == "OK"].copy()

print("\n========== DURATION AUDIT ==========")

for group in ["healthy", "epileptic"]:

    data = df[df["group"] == group]
    durations = data["duration_s"]

    print(f"\nGroup: {group}")
    print("Total recordings:", len(data))
    print("Shortest duration:", round(durations.min(), 2), "seconds")
    print("Median duration:", round(durations.median(), 2), "seconds")
    print("Longest duration:", round(durations.max(), 2), "seconds")

    print("Below 120 seconds:", (durations < 120).sum())
    print("Below 660 seconds:", (durations < 660).sum())
    print("At least 660 seconds:", (durations >= 660).sum())

print("\n========== SHORT RECORDINGS ==========")

short = df[df["duration_s"] < 120]

print("Total recordings below 120 seconds:", len(short))
print(short.groupby("group").size())

print("\n========== RECORDINGS BELOW 11 MINUTES ==========")

short_crop = df[df["duration_s"] < 660]

print("Total recordings below 660 seconds:", len(short_crop))
print(short_crop.groupby("group").size())