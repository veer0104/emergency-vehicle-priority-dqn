from pathlib import Path

import pandas as pd


INPUT_FILE = Path("results/comparison_fixed_time_vs_rule_based.csv")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Comparison file not found: {INPUT_FILE}")

comparison = pd.read_csv(INPUT_FILE)

columns = [
    "run_id",
    "ambulance_departure_time",
    "ambulance_travel_time_fixed_time",
    "ambulance_travel_time_rule_based",
    "ambulance_travel_time_reduction_s",
    "ambulance_waiting_time_fixed_time",
    "ambulance_waiting_time_rule_based",
    "ambulance_wait_reduction_s",
    "ambulance_stops_fixed_time",
    "ambulance_stops_rule_based",
    "avg_car_waiting_time_fixed_time",
    "avg_car_waiting_time_rule_based",
    "total_completed_vehicles_fixed_time",
    "total_completed_vehicles_rule_based",
]

view = comparison[columns].rename(columns={
    "run_id": "Run",
    "ambulance_departure_time": "Ambulance departure (s)",
    "ambulance_travel_time_fixed_time": "Fixed travel (s)",
    "ambulance_travel_time_rule_based": "Rule travel (s)",
    "ambulance_travel_time_reduction_s": "Travel saved (s)",
    "ambulance_waiting_time_fixed_time": "Fixed wait (s)",
    "ambulance_waiting_time_rule_based": "Rule wait (s)",
    "ambulance_wait_reduction_s": "Wait saved (s)",
    "ambulance_stops_fixed_time": "Fixed stops",
    "ambulance_stops_rule_based": "Rule stops",
    "avg_car_waiting_time_fixed_time": "Fixed car wait (s)",
    "avg_car_waiting_time_rule_based": "Rule car wait (s)",
    "total_completed_vehicles_fixed_time": "Fixed throughput",
    "total_completed_vehicles_rule_based": "Rule throughput",
})

float_columns = view.select_dtypes(include="number").columns
view[float_columns] = view[float_columns].round(2)

print("\nFIXED-TIME VS RULE-BASED: AMBULANCE PRIORITY COMPARISON\n")
print(view.to_string(index=False))

summary = pd.DataFrame({
    "Metric": [
        "Mean ambulance travel time (s)",
        "Mean ambulance waiting time (s)",
        "Mean ambulance stops",
        "Mean normal-car waiting time (s)",
        "Mean completed vehicles",
    ],
    "Fixed-time": [
        comparison["ambulance_travel_time_fixed_time"].mean(),
        comparison["ambulance_waiting_time_fixed_time"].mean(),
        comparison["ambulance_stops_fixed_time"].mean(),
        comparison["avg_car_waiting_time_fixed_time"].mean(),
        comparison["total_completed_vehicles_fixed_time"].mean(),
    ],
    "Rule-based": [
        comparison["ambulance_travel_time_rule_based"].mean(),
        comparison["ambulance_waiting_time_rule_based"].mean(),
        comparison["ambulance_stops_rule_based"].mean(),
        comparison["avg_car_waiting_time_rule_based"].mean(),
        comparison["total_completed_vehicles_rule_based"].mean(),
    ],
})

summary["Difference (fixed - rule)"] = summary["Fixed-time"] - summary["Rule-based"]
summary = summary.round(2)

print("\nMEAN RESULTS ACROSS ALL SCENARIOS\n")
print(summary.to_string(index=False))

output_file = Path("results/comparison_readable.csv")
view.to_csv(output_file, index=False)
print(f"\nReadable table saved to: {output_file}")
