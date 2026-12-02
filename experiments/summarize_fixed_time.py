#prints summary using the csv

import pandas as pd
from pathlib import Path

INPUT_FILE = Path("results/csv/fixed_time_results.csv")

df = pd.read_csv(INPUT_FILE)

ambulance = df[df["vehicle_type"] == "ambulance"]
cars = df[df["vehicle_type"] == "car"]

print("\nFIXED-TIME BASELINE SUMMARY")
print("-" * 40)

if not ambulance.empty:
    row = ambulance.iloc[0]
    print(f"Ambulance travel time: {row['travel_time']:.2f} s")
    print(f"Ambulance waiting time: {row['waiting_time']:.2f} s")
    print(f"Ambulance stops: {int(row['stops'])}")
    print(f"Ambulance time loss: {row['time_loss']:.2f} s")

print(f"Average normal-car travel time: {cars['travel_time'].mean():.2f} s")
print(f"Average normal-car waiting time: {cars['waiting_time'].mean():.2f} s")
print(f"Average normal-car stops: {cars['stops'].mean():.2f}")
print(f"Total completed vehicles: {len(df)}")
