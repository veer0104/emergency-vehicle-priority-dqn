import argparse
import csv
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIO_DIR = PROJECT_ROOT / "scenario"
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_DIR = RESULTS_DIR / "csv"
CONFIG_FILE = SCENARIO_DIR / "simulation.sumocfg"


def convert_tripinfo(input_file: Path, output_file: Path, controller: str, run_id: int, seed: int) -> pd.DataFrame:
    tree = ET.parse(input_file)
    root = tree.getroot()
    rows = []

    for trip in root.findall("tripinfo"):
        rows.append({
            "run_id": run_id,
            "seed": seed,
            "controller": controller,
            "vehicle_id": trip.get("id"),
            "vehicle_type": trip.get("vType"),
            "depart_time": float(trip.get("depart", 0)),
            "arrival_time": float(trip.get("arrival", 0)),
            "travel_time": float(trip.get("duration", 0)),
            "waiting_time": float(trip.get("waitingTime", 0)),
            "stops": int(float(trip.get("waitingCount", 0))),
            "time_loss": float(trip.get("timeLoss", 0)),
        })

    df = pd.DataFrame(rows)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    return df


def summarize(df: pd.DataFrame) -> dict:
    ambulance = df[df["vehicle_type"] == "ambulance"]
    cars = df[df["vehicle_type"] == "car"]

    return {
        "ambulance_travel_time": ambulance["travel_time"].mean() if not ambulance.empty else float("nan"),
        "ambulance_waiting_time": ambulance["waiting_time"].mean() if not ambulance.empty else float("nan"),
        "ambulance_stops": ambulance["stops"].mean() if not ambulance.empty else float("nan"),
        "ambulance_time_loss": ambulance["time_loss"].mean() if not ambulance.empty else float("nan"),
        "avg_car_travel_time": cars["travel_time"].mean() if not cars.empty else float("nan"),
        "avg_car_waiting_time": cars["waiting_time"].mean() if not cars.empty else float("nan"),
        "avg_car_stops": cars["stops"].mean() if not cars.empty else float("nan"),
        "total_completed_vehicles": len(df),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run repeated SUMO experiments and automatically save XML, CSV, and summary results."
    )
    parser.add_argument(
        "controller",
        help="Experiment/controller label, e.g. fixed_time, rule_based, or drl",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of runs to execute (default: 1)",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=1,
        help="Starting SUMO random seed (default: 1)",
    )
    args = parser.parse_args()

    if args.runs < 1:
        raise ValueError("--runs must be at least 1")
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"SUMO config not found: {CONFIG_FILE}")

    controller_dir = RESULTS_DIR / args.controller
    tripinfo_dir = controller_dir / "tripinfo"
    csv_dir = controller_dir / "csv"
    tripinfo_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    for run_id in range(1, args.runs + 1):
        seed = args.seed_start + run_id - 1
        tripinfo_file = tripinfo_dir / f"run_{run_id:02d}_seed_{seed}.xml"
        csv_file = csv_dir / f"run_{run_id:02d}_seed_{seed}.csv"

        command = [
            "sumo",
            "-c", str(CONFIG_FILE),
            "--seed", str(seed),
            "--tripinfo-output", str(tripinfo_file),
            "--tripinfo-output.write-unfinished", "true",
            "--no-step-log", "true",
        ]

        print(f"\nRunning {args.controller}: run {run_id}/{args.runs}, seed={seed}")
        subprocess.run(command, cwd=SCENARIO_DIR, check=True)

        df = convert_tripinfo(tripinfo_file, csv_file, args.controller, run_id, seed)
        summary = summarize(df)
        summary.update({"run_id": run_id, "seed": seed})
        summaries.append(summary)

        print(f"Saved: {tripinfo_file.relative_to(PROJECT_ROOT)}")
        print(f"Saved: {csv_file.relative_to(PROJECT_ROOT)}")
        print(f"Ambulance travel time: {summary['ambulance_travel_time']:.2f} s")
        print(f"Ambulance waiting time: {summary['ambulance_waiting_time']:.2f} s")

    summary_df = pd.DataFrame(summaries)
    summary_file = controller_dir / "summary_all_runs.csv"
    summary_df.to_csv(summary_file, index=False)

    numeric_columns = [
        "ambulance_travel_time",
        "ambulance_waiting_time",
        "ambulance_stops",
        "ambulance_time_loss",
        "avg_car_travel_time",
        "avg_car_waiting_time",
        "avg_car_stops",
        "total_completed_vehicles",
    ]

    aggregate = summary_df[numeric_columns].agg(["mean", "std", "min", "max"])
    aggregate_file = controller_dir / "summary_aggregate.csv"
    aggregate.to_csv(aggregate_file)

    print("\nAll experiments completed.")
    print(f"Per-run summary: {summary_file.relative_to(PROJECT_ROOT)}")
    print(f"Aggregate summary: {aggregate_file.relative_to(PROJECT_ROOT)}")
    print("\nMean results across runs:")
    print(aggregate.loc["mean"].round(2).to_string())


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"SUMO failed with exit code {error.returncode}", file=sys.stderr)
        sys.exit(error.returncode)
