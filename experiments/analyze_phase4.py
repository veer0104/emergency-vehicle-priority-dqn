from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


INPUT_FILE = Path("results/comparison_fixed_time_vs_rule_based.csv")
FIGURES_DIR = Path("results/figures")
OUTPUT_FILE = Path("results/phase4_summary.csv")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Missing comparison file: {INPUT_FILE}\n"
        "Run the 'both controllers' experiment first."
    )

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

summary = pd.DataFrame({
    "Metric": [
        "Ambulance travel time (s)",
        "Ambulance waiting time (s)",
        "Ambulance stops",
        "Average normal-car waiting time (s)",
        "Completed vehicles",
    ],
    "Fixed-time": [
        df["ambulance_travel_time_fixed_time"].mean(),
        df["ambulance_waiting_time_fixed_time"].mean(),
        df["ambulance_stops_fixed_time"].mean(),
        df["avg_car_waiting_time_fixed_time"].mean(),
        df["total_completed_vehicles_fixed_time"].mean(),
    ],
    "Rule-based": [
        df["ambulance_travel_time_rule_based"].mean(),
        df["ambulance_waiting_time_rule_based"].mean(),
        df["ambulance_stops_rule_based"].mean(),
        df["avg_car_waiting_time_rule_based"].mean(),
        df["total_completed_vehicles_rule_based"].mean(),
    ],
})

summary["Absolute change (fixed - rule)"] = (
    summary["Fixed-time"] - summary["Rule-based"]
)

summary["Percentage improvement"] = (
    summary["Absolute change (fixed - rule)"]
    / summary["Fixed-time"]
    * 100
)

summary.loc[
    summary["Metric"] == "Average normal-car waiting time (s)",
    "Percentage improvement"
] = (
    (summary.loc[
        summary["Metric"] == "Average normal-car waiting time (s)",
        "Rule-based"
    ].iloc[0]
    - summary.loc[
        summary["Metric"] == "Average normal-car waiting time (s)",
        "Fixed-time"
    ].iloc[0])
    / summary.loc[
        summary["Metric"] == "Average normal-car waiting time (s)",
        "Fixed-time"
    ].iloc[0]
    * 100
)

summary.loc[
    summary["Metric"] == "Average normal-car waiting time (s)",
    "Absolute change (fixed - rule)"
] = (
    summary.loc[
        summary["Metric"] == "Average normal-car waiting time (s)",
        "Fixed-time"
    ].iloc[0]
    - summary.loc[
        summary["Metric"] == "Average normal-car waiting time (s)",
        "Rule-based"
    ].iloc[0]
)

summary = summary.round(2)
summary.to_csv(OUTPUT_FILE, index=False)

print("\nPHASE 4: FIXED-TIME VS RULE-BASED SUMMARY\n")
print(summary.to_string(index=False))
print(f"\nSaved summary table: {OUTPUT_FILE}")

# Graph 1: Ambulance waiting time by departure time
plt.figure(figsize=(9, 5))
plt.plot(
    df["ambulance_departure_time"],
    df["ambulance_waiting_time_fixed_time"],
    marker="o",
    linewidth=2,
    label="Fixed-time",
)
plt.plot(
    df["ambulance_departure_time"],
    df["ambulance_waiting_time_rule_based"],
    marker="o",
    linewidth=2,
    label="Rule-based",
)
plt.xlabel("Ambulance departure time (s)")
plt.ylabel("Ambulance waiting time (s)")
plt.title("Ambulance Waiting Time Across Scenarios")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "ambulance_waiting_time_by_scenario.png", dpi=200)
plt.close()

# Graph 2: Ambulance travel time by departure time
plt.figure(figsize=(9, 5))
plt.plot(
    df["ambulance_departure_time"],
    df["ambulance_travel_time_fixed_time"],
    marker="o",
    linewidth=2,
    label="Fixed-time",
)
plt.plot(
    df["ambulance_departure_time"],
    df["ambulance_travel_time_rule_based"],
    marker="o",
    linewidth=2,
    label="Rule-based",
)
plt.xlabel("Ambulance departure time (s)")
plt.ylabel("Ambulance travel time (s)")
plt.title("Ambulance Travel Time Across Scenarios")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "ambulance_travel_time_by_scenario.png", dpi=200)
plt.close()

# Graph 3: Mean comparison
mean_metrics = pd.DataFrame({
    "Fixed-time": [
        df["ambulance_travel_time_fixed_time"].mean(),
        df["ambulance_waiting_time_fixed_time"].mean(),
        df["avg_car_waiting_time_fixed_time"].mean(),
    ],
    "Rule-based": [
        df["ambulance_travel_time_rule_based"].mean(),
        df["ambulance_waiting_time_rule_based"].mean(),
        df["avg_car_waiting_time_rule_based"].mean(),
    ],
}, index=[
    "Ambulance travel time",
    "Ambulance waiting time",
    "Normal-car waiting time",
])

ax = mean_metrics.plot(
    kind="bar",
    figsize=(10, 5),
    rot=0,
    ylabel="Time (seconds)",
    title="Mean Performance Comparison",
)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "mean_performance_comparison.png", dpi=200)
plt.close()

print("\nSaved graphs:")
print(FIGURES_DIR / "ambulance_waiting_time_by_scenario.png")
print(FIGURES_DIR / "ambulance_travel_time_by_scenario.png")
print(FIGURES_DIR / "mean_performance_comparison.png")
