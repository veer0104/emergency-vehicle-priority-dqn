#this file converts xml results to csv for analysis

import csv
import xml.etree.ElementTree as ET
from pathlib import Path

INPUT_FILE = Path("results/fixed_time_tripinfo.xml")
OUTPUT_FILE = Path("results/csv/fixed_time_results.csv")

tree = ET.parse(INPUT_FILE)
root = tree.getroot()

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

rows = []

for trip in root.findall("tripinfo"):
    depart = float(trip.get("depart", 0))
    arrival = float(trip.get("arrival", 0))
    duration = float(trip.get("duration", 0))
    waiting_time = float(trip.get("waitingTime", 0))
    waiting_count = int(float(trip.get("waitingCount", 0)))
    time_loss = float(trip.get("timeLoss", 0))

    rows.append({
        "run_id": 1,
        "controller": "fixed_time",
        "vehicle_id": trip.get("id"),
        "vehicle_type": trip.get("vType"),
        "depart_time": depart,
        "arrival_time": arrival,
        "travel_time": duration,
        "waiting_time": waiting_time,
        "stops": waiting_count,
        "time_loss": time_loss,
    })

fieldnames = [
    "run_id",
    "controller",
    "vehicle_id",
    "vehicle_type",
    "depart_time",
    "arrival_time",
    "travel_time",
    "waiting_time",
    "stops",
    "time_loss",
]

with OUTPUT_FILE.open("w", newline="") as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} vehicle records to: {OUTPUT_FILE}")

ambulances = [row for row in rows if row["vehicle_type"] == "ambulance"]

if ambulances:
    ambulance = ambulances[0]
    print("\nAmbulance baseline metrics")
    print(f"Travel time: {ambulance['travel_time']:.2f} s")
    print(f"Waiting time: {ambulance['waiting_time']:.2f} s")
    print(f"Stops: {ambulance['stops']}")
    print(f"Time loss: {ambulance['time_loss']:.2f} s")
else:
    print("\nWarning: ambulance_001 was not found in tripinfo output.")
