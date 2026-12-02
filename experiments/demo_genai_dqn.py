import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from genai.result_explainer import explain_results
from genai.scenario_generator import generate_scenario
from genai.scenario_schema import validate_proposal


ROOT = Path(__file__).resolve().parent.parent
MODEL_FILE = ROOT / "models" / "best_dqn_model.pth"
OUTPUT_DIR = ROOT / "results" / "genai"


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def collect_metrics(env):
    records = list(env.completed_vehicle_data.values())

    if any(record["type"] == "unknown" for record in records):
        raise RuntimeError(
            "Unknown vehicle types found. Check vehicle tracking."
        )

    ambulances = [
        record for record in records
        if record["type"] == env.AMBULANCE_TYPE
    ]

    if len(ambulances) != 1:
        raise RuntimeError(
            f"Expected one completed ambulance; found {len(ambulances)}."
        )

    ambulance = ambulances[0]

    if ambulance["travel_time"] <= 0:
        raise RuntimeError("Invalid ambulance travel-time measurement.")

    cars = [
        record for record in records
        if record["type"] != env.AMBULANCE_TYPE
    ]

    return {
        "ambulance_travel_time": float(ambulance["travel_time"]),
        "ambulance_waiting_time": float(ambulance["waiting_time"]),
        "ambulance_stops": int(ambulance["stops"]),
        "avg_car_waiting_time": (
            sum(float(car["waiting_time"]) for car in cars) / len(cars)
            if cars else None
        ),
        "total_completed_vehicles": len(records),
    }


def run_simulation(scenario, run_dir):
    from agents.dqn_agent import DQNAgent
    from core.traffic_env import EmergencyTrafficEnv

    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"DQN checkpoint missing: {MODEL_FILE}")

    agent = DQNAgent(state_size=9, action_size=3)
    agent.load(MODEL_FILE)
    agent.epsilon = 0.0

    env = EmergencyTrafficEnv(
        ambulance_departure=scenario.ambulance_departure,
        use_gui=scenario.use_gui,
    )

    total_reward = 0.0
    action_counts = {0: 0, 1: 0, 2: 0}
    steps = 0
    done = False

    try:
        state = env.reset()

        with (run_dir / "action_log.jsonl").open(
            "w", encoding="utf-8"
        ) as log:
            while not done:
                action = agent.select_action(state, training=False)
                next_state, reward, done, info = env.step(action)

                total_reward += float(reward)
                action_counts[action] += 1
                steps += 1

                log.write(json.dumps({
                    "time_after_step": float(info["simulation_time"]),
                    "state_before_action": state.tolist(),
                    "action_requested": int(action),
                    "phase_after_step": int(info["current_phase"]),
                    "ambulance_active_after_step": bool(
                        info["ambulance_present"]
                    ),
                    "reward": float(reward),
                }) + "\n")

                if info["ambulance_present"]:
                    print(
                        f"Time={info['simulation_time']:6.1f}s | "
                        f"Requested action={action} | "
                        f"Phase={info['current_phase']} | "
                        f"Reward={reward:8.2f}"
                    )

                state = next_state

                if scenario.use_gui:
                    time.sleep(0.25)

        metrics = collect_metrics(env)
        metrics.update({
            "episode_reward": total_reward,
            "steps": steps,
            "action_counts": action_counts,
        })

        return metrics

    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Generate and validate a scenario without starting SUMO.",
    )
    args = parser.parse_args()

    print("\nGENAI-ASSISTED DQN SIMULATION")
    print("Supported: one North–South ambulance, existing traffic.")
    print("Departure: 30–330 simulated seconds.")
    print("Example: Show an ambulance departing at 75 seconds.")
    print("Type q to quit.\n")

    while True:
        request = input("Describe your scenario: ").strip()

        if request.lower() in {"q", "quit", "exit"}:
            return

        if not request:
            continue

        run_dir = OUTPUT_DIR / datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
        run_dir.mkdir(parents=True)

        (run_dir / "request.txt").write_text(
            request + "\n", encoding="utf-8"
        )

        try:
            print("\nGenerating scenario using the hosted LLM...")
            proposal = generate_scenario(request)

            save_json(
                run_dir / "proposal.json",
                proposal.model_dump(),
            )

            scenario = validate_proposal(proposal)

        except Exception as exc:
            print(f"\nScenario not accepted: {exc}\n")
            (run_dir / "error.txt").write_text(
                str(exc), encoding="utf-8"
            )
            continue

        print("\nValidated scenario:")
        print(scenario.model_dump_json(indent=2))

        save_json(
            run_dir / "validated_scenario.json",
            scenario.model_dump(),
        )

        if args.preview_only:
            print("\nPreview complete. SUMO was not started.")
            return

        confirmed = input(
            "\nCheck the parameters above. Run this exact scenario? [y/N]: "
        ).strip().lower()

        if confirmed != "y":
            print("Cancelled. SUMO was not started.")
            return

        try:
            metrics = run_simulation(scenario, run_dir)
        except Exception as exc:
            print(f"\nSimulation failed: {exc}")
            (run_dir / "error.txt").write_text(
                str(exc), encoding="utf-8"
            )
            return

        save_json(run_dir / "metrics.json", metrics)

        print("\nRECORDED RESULTS")
        print(json.dumps(metrics, indent=2))

        print("\nGenerating a report from the recorded results...")

        try:
            report = explain_results(
                scenario.model_dump(),
                metrics,
            )
        except Exception as exc:
            print(f"Report generation failed: {exc}")
            print(f"Recorded metrics remain saved in: {run_dir}")
            return

        (run_dir / "generated_report.md").write_text(
            report + "\n", encoding="utf-8"
        )

        print("\nGENERATED REPORT — REVIEW BEFORE USE")
        print(report)
        print(f"\nRun records saved in: {run_dir}")
        return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCancelled.")
