import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIO_DIR = PROJECT_ROOT / "scenario"
RESULTS_DIR = PROJECT_ROOT / "results"
CONFIG_FILE = SCENARIO_DIR / "simulation.sumocfg"
ORIGINAL_ROUTE_FILE = SCENARIO_DIR / "routes.rou.xml"
TEMP_ROUTE_FILE = SCENARIO_DIR / "routes_experiment.rou.xml"
RULE_BASED_CONTROLLER = PROJECT_ROOT / "controllers" / "rule_based.py"


CONTROLLERS = {
    "fixed_time": "Fixed-time SUMO signal program",
    "rule_based": "Rule-based emergency-priority controller",
}


def ask_mode() -> list[str]:
    print("\nChoose experiment mode:")
    print("1 - Run fixed-time baseline only")
    print("2 - Run rule-based controller only")
    print("3 - Run both fixed-time and rule-based controllers")

    while True:
        choice = input("Enter 1, 2, or 3: ").strip()
        if choice == "1":
            return ["fixed_time"]
        if choice == "2":
            return ["rule_based"]
        if choice == "3":
            return ["fixed_time", "rule_based"]
        print("Invalid choice. Enter 1, 2, or 3.")


def ask_departure_times() -> list[float]:
    while True:
        try:
            run_count = int(input("\nHow many ambulance scenarios/runs? ").strip())
            if run_count > 0:
                break
        except ValueError:
            pass
        print("Enter a whole number greater than 0.")

    print("\nEnter an ambulance departure time for each run in simulation seconds.")
    print("Example: 30 means ambulance_001 enters at simulation second 30.")

    departure_times = []
    for run_id in range(1, run_count + 1):
        while True:
            try:
                departure_time = float(
                    input(f"Departure time for run {run_id}: ").strip()
                )
                if departure_time >= 0:
                    departure_times.append(departure_time)
                    break
            except ValueError:
                pass
            print("Enter a non-negative number, such as 30, 90, or 150.")

    return departure_times


def create_temporary_route_file(departure_time: float) -> None:
    route_text = ORIGINAL_ROUTE_FILE.read_text(encoding="utf-8")

    pattern = r'(<vehicle\s+id="ambulance_001"[\s\S]*?\bdepart=")[^"]+("[\s\S]*?/>)'
    replacement = rf'\g<1>{departure_time:g}\g<2>'
    updated_text, replacements = re.subn(pattern, replacement, route_text, count=1)

    if replacements != 1:
        raise RuntimeError(
            "Could not find ambulance_001 with a depart attribute in routes.rou.xml."
        )

    TEMP_ROUTE_FILE.write_text(updated_text, encoding="utf-8")


def convert_tripinfo(
    xml_file: Path,
    csv_file: Path,
    controller: str,
    run_id: int,
    departure_time: float,
) -> pd.DataFrame:
    tree = ET.parse(xml_file)
    root = tree.getroot()
    rows = []

    for trip in root.findall("tripinfo"):
        rows.append({
            "run_id": run_id,
            "controller": controller,
            "ambulance_departure_time": departure_time,
            "vehicle_id": trip.get("id"),
            "vehicle_type": trip.get("vType"),
            "depart_time": float(trip.get("depart", 0)),
            "arrival_time": float(trip.get("arrival", 0)),
            "travel_time": float(trip.get("duration", 0)),
            "waiting_time": float(trip.get("waitingTime", 0)),
            "stops": int(float(trip.get("waitingCount", 0))),
            "time_loss": float(trip.get("timeLoss", 0)),
        })

    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(csv_file, index=False)
    return dataframe


def summarize_run(
    dataframe: pd.DataFrame,
    controller: str,
    run_id: int,
    departure_time: float,
) -> dict:
    ambulance = dataframe[dataframe["vehicle_type"] == "ambulance"]
    cars = dataframe[dataframe["vehicle_type"] == "car"]

    summary = {
        "run_id": run_id,
        "controller": controller,
        "ambulance_departure_time": departure_time,
        "ambulance_travel_time": float("nan"),
        "ambulance_waiting_time": float("nan"),
        "ambulance_stops": float("nan"),
        "ambulance_time_loss": float("nan"),
        "avg_car_travel_time": cars["travel_time"].mean() if not cars.empty else float("nan"),
        "avg_car_waiting_time": cars["waiting_time"].mean() if not cars.empty else float("nan"),
        "avg_car_stops": cars["stops"].mean() if not cars.empty else float("nan"),
        "total_completed_vehicles": len(dataframe),
    }

    if not ambulance.empty:
        ambulance_row = ambulance.iloc[0]
        summary.update({
            "ambulance_travel_time": ambulance_row["travel_time"],
            "ambulance_waiting_time": ambulance_row["waiting_time"],
            "ambulance_stops": ambulance_row["stops"],
            "ambulance_time_loss": ambulance_row["time_loss"],
        })

    return summary


def run_fixed_time(route_file: Path, tripinfo_file: Path) -> None:
    command = [
        "sumo",
        "-c", str(CONFIG_FILE),
        "--route-files", str(route_file),
        "--tripinfo-output", str(tripinfo_file),
        "--tripinfo-output.write-unfinished", "true",
        "--no-step-log", "true",
    ]
    subprocess.run(command, cwd=SCENARIO_DIR, check=True)


def run_rule_based(route_file: Path, tripinfo_file: Path) -> None:
    command = [
        sys.executable,
        str(RULE_BASED_CONTROLLER),
        "--route-file", str(route_file),
        "--tripinfo-output", str(tripinfo_file),
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def run_controller_scenarios(controller: str, departure_times: list[float]) -> pd.DataFrame:
    controller_dir = RESULTS_DIR / controller
    tripinfo_dir = controller_dir / "tripinfo"
    csv_dir = controller_dir / "csv"
    tripinfo_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    for run_id, departure_time in enumerate(departure_times, start=1):
        label = f"run_{run_id:02d}_depart_{departure_time:g}"
        tripinfo_file = tripinfo_dir / f"{label}.xml"
        csv_file = csv_dir / f"{label}.csv"

        create_temporary_route_file(departure_time)

        print("\n" + "=" * 68)
        print(f"Controller: {controller}")
        print(f"Scenario: run {run_id}/{len(departure_times)}")
        print(f"Ambulance departure time: {departure_time:g} s")
        print("=" * 68)

        if controller == "fixed_time":
            run_fixed_time(TEMP_ROUTE_FILE, tripinfo_file)
        elif controller == "rule_based":
            run_rule_based(TEMP_ROUTE_FILE, tripinfo_file)
        else:
            raise ValueError(f"Unsupported controller: {controller}")

        dataframe = convert_tripinfo(
            tripinfo_file,
            csv_file,
            controller,
            run_id,
            departure_time,
        )
        summary = summarize_run(dataframe, controller, run_id, departure_time)
        summaries.append(summary)

        print(f"Ambulance travel time: {summary['ambulance_travel_time']:.2f} s")
        print(f"Ambulance waiting time: {summary['ambulance_waiting_time']:.2f} s")
        print(f"Ambulance stops: {summary['ambulance_stops']:.0f}")
        print(f"Saved XML: {tripinfo_file.relative_to(PROJECT_ROOT)}")
        print(f"Saved CSV: {csv_file.relative_to(PROJECT_ROOT)}")

    summary_dataframe = pd.DataFrame(summaries)
    summary_file = controller_dir / "summary_all_runs.csv"
    summary_dataframe.to_csv(summary_file, index=False)

    aggregate_columns = [
        "ambulance_travel_time",
        "ambulance_waiting_time",
        "ambulance_stops",
        "ambulance_time_loss",
        "avg_car_travel_time",
        "avg_car_waiting_time",
        "avg_car_stops",
        "total_completed_vehicles",
    ]
    aggregate_dataframe = summary_dataframe[aggregate_columns].agg(["mean", "std", "min", "max"])
    aggregate_file = controller_dir / "summary_aggregate.csv"
    aggregate_dataframe.to_csv(aggregate_file)

    print("\n" + "-" * 68)
    print(f"Completed {controller} experiments.")
    print(f"Per-run summary: {summary_file.relative_to(PROJECT_ROOT)}")
    print(f"Aggregate summary: {aggregate_file.relative_to(PROJECT_ROOT)}")
    print("-" * 68)

    return summary_dataframe


def save_paired_comparison(
    fixed_time: pd.DataFrame,
    rule_based: pd.DataFrame,
) -> None:
    comparison = fixed_time.merge(
        rule_based,
        on=["run_id", "ambulance_departure_time"],
        suffixes=("_fixed_time", "_rule_based"),
    )

    comparison["ambulance_wait_reduction_s"] = (
        comparison["ambulance_waiting_time_fixed_time"]
        - comparison["ambulance_waiting_time_rule_based"]
    )
    comparison["ambulance_travel_time_reduction_s"] = (
        comparison["ambulance_travel_time_fixed_time"]
        - comparison["ambulance_travel_time_rule_based"]
    )

    comparison_file = RESULTS_DIR / "comparison_fixed_time_vs_rule_based.csv"
    comparison.to_csv(comparison_file, index=False)

    print("\n" + "=" * 68)
    print("PAIRED COMPARISON SAVED")
    print("=" * 68)
    print(f"File: {comparison_file.relative_to(PROJECT_ROOT)}")
    print("Mean ambulance waiting-time reduction (seconds): "
          f"{comparison['ambulance_wait_reduction_s'].mean():.2f}")
    print("Mean ambulance travel-time reduction (seconds): "
          f"{comparison['ambulance_travel_time_reduction_s'].mean():.2f}")


def main() -> None:
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(f"SUMO config not found: {CONFIG_FILE}")
    if not ORIGINAL_ROUTE_FILE.exists():
        raise FileNotFoundError(f"Original route file not found: {ORIGINAL_ROUTE_FILE}")
    if not RULE_BASED_CONTROLLER.exists():
        raise FileNotFoundError(f"Rule-based controller not found: {RULE_BASED_CONTROLLER}")

    selected_controllers = ask_mode()
    departure_times = ask_departure_times()

    results_by_controller = {}

    try:
        for controller in selected_controllers:
            results_by_controller[controller] = run_controller_scenarios(
                controller,
                departure_times,
            )
    finally:
        if TEMP_ROUTE_FILE.exists():
            TEMP_ROUTE_FILE.unlink()

    if selected_controllers == ["fixed_time", "rule_based"]:
        save_paired_comparison(
            results_by_controller["fixed_time"],
            results_by_controller["rule_based"],
        )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"\nSUMO/controller process failed with exit code {error.returncode}.", file=sys.stderr)
        sys.exit(error.returncode)
    except KeyboardInterrupt:
        print("\nExperiment stopped by user.")
        sys.exit(1)
