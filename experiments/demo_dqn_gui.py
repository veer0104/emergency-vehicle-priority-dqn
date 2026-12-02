import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from agents.dqn_agent import DQNAgent
from core.traffic_env import EmergencyTrafficEnv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_FILE = PROJECT_ROOT / "models" / "best_dqn_model.pth"
RESULTS_DIR = PROJECT_ROOT / "results" / "demonstrations"

MIN_DEPARTURE_TIME = 30
MAX_DEPARTURE_TIME = 330

GUI_DELAY_SECONDS = 0.25


def ask_departure_time():
    print("\n" + "=" * 76)
    print("DQN AMBULANCE-PRIORITY DEMONSTRATION")
    print("=" * 76)
    print(
        "Enter the ambulance departure time in simulated seconds."
    )
    print(
        f"Allowed range: {MIN_DEPARTURE_TIME} to "
        f"{MAX_DEPARTURE_TIME} seconds."
    )
    print(
        "Recommended unseen demonstration values: 60, 180, or 300."
    )
    print(
        "Reference trained/evaluated values: 30, 90, 150, 210, 270, 330."
    )
    print(
        "Type q and press Enter to cancel."
    )
    print("=" * 76)

    while True:
        user_input = input(
            f"\nAmbulance departure time "
            f"({MIN_DEPARTURE_TIME}-{MAX_DEPARTURE_TIME} s): "
        ).strip()

        if user_input.lower() in {"q", "quit", "exit"}:
            return None

        try:
            departure_time = float(user_input)
        except ValueError:
            print(
                "Invalid input. Enter a whole number or decimal number, "
                "for example: 60"
            )
            continue

        if not (
            MIN_DEPARTURE_TIME
            <= departure_time
            <= MAX_DEPARTURE_TIME
        ):
            print(
                f"Please enter a value between "
                f"{MIN_DEPARTURE_TIME} and {MAX_DEPARTURE_TIME}."
            )
            continue

        return departure_time


def collect_metrics(env):
    ambulance_metrics = {
        "travel_time": 0.0,
        "waiting_time": 0.0,
        "stops": 0,
    }

    normal_car_waiting_times = []

    for vehicle_id in env.completed_vehicle_ids:
        vehicle_data = env.completed_vehicle_data[vehicle_id]

        if vehicle_data["type"] == env.AMBULANCE_TYPE:
            ambulance_metrics["travel_time"] = (
                vehicle_data["travel_time"]
            )
            ambulance_metrics["waiting_time"] = (
                vehicle_data["waiting_time"]
            )
            ambulance_metrics["stops"] = vehicle_data["stops"]
        else:
            normal_car_waiting_times.append(
                vehicle_data["waiting_time"]
            )

    average_car_waiting_time = (
        float(np.mean(normal_car_waiting_times))
        if normal_car_waiting_times
        else 0.0
    )

    return {
        "ambulance_travel_time": ambulance_metrics["travel_time"],
        "ambulance_waiting_time": ambulance_metrics["waiting_time"],
        "ambulance_stops": ambulance_metrics["stops"],
        "avg_car_waiting_time": average_car_waiting_time,
        "total_completed_vehicles": len(
            env.completed_vehicle_ids
        ),
    }


def save_demo_result(result):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / "dqn_gui_demo_results.csv"

    fieldnames = [
        "run_timestamp",
        "ambulance_departure_time",
        "ambulance_travel_time",
        "ambulance_waiting_time",
        "ambulance_stops",
        "avg_car_waiting_time",
        "total_completed_vehicles",
        "episode_reward",
        "steps",
        "action_0_keep",
        "action_1_ns_priority",
        "action_2_ew_priority",
    ]

    file_exists = output_file.exists()

    with open(
        output_file,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(result)

    return output_file


def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"\nDQN model not found:\n{MODEL_FILE}\n\n"
            "Train the model first with:\n"
            "python -m experiments.train_dqn"
        )

    departure_time = ask_departure_time()

    if departure_time is None:
        print("\nDemonstration cancelled.")
        return

    print("\nStarting SUMO-GUI demonstration...")
    print("The trained DQN is running with exploration disabled.")
    print("Policy mode: epsilon = 0.0")
    print(
        "Do not manually change the traffic signal while the "
        "demonstration is running."
    )
    print(
        "Watch the ambulance travel from the North approach "
        "through intersection J.\n"
    )

    agent = DQNAgent(
        state_size=9,
        action_size=3,
    )

    agent.load(MODEL_FILE)
    agent.epsilon = 0.0

    env = EmergencyTrafficEnv(
        ambulance_departure=departure_time,
        use_gui=True,
    )

    state = env.reset()

    done = False
    step_count = 0
    episode_reward = 0.0
    actions = []

    ambulance_has_appeared = False
    ambulance_has_cleared = False

    print("=" * 76)
    print(
        f"SIMULATION STARTED: ambulance departure = "
        f"{departure_time:.1f} seconds"
    )
    print("=" * 76)

    while not done:
        action = agent.select_action(
            state,
            training=False,
        )

        next_state, reward, done, info = env.step(action)

        actions.append(action)
        episode_reward += reward
        step_count += 1

        ambulance_active = info["ambulance_present"]

        if ambulance_active and not ambulance_has_appeared:
            ambulance_has_appeared = True

            print(
                "\n[EVENT] Ambulance detected. "
                "DQN is now making priority decisions."
            )

        if ambulance_active:
            action_names = {
                0: "Keep current phase",
                1: "Request North-South priority",
                2: "Request East-West priority",
            }

            print(
                f"Time={info['simulation_time']:6.1f}s | "
                f"Action={action} ({action_names[action]}) | "
                f"Phase={info['current_phase']} | "
                f"Reward={reward:8.2f}"
            )

        if (
            ambulance_has_appeared
            and not ambulance_active
            and not ambulance_has_cleared
        ):
            ambulance_has_cleared = True

            print(
                "\n[EVENT] Ambulance cleared the network."
            )

        state = next_state

        time.sleep(GUI_DELAY_SECONDS)

    metrics = collect_metrics(env)

    result = {
        "run_timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "ambulance_departure_time": departure_time,
        "ambulance_travel_time": metrics[
            "ambulance_travel_time"
        ],
        "ambulance_waiting_time": metrics[
            "ambulance_waiting_time"
        ],
        "ambulance_stops": metrics["ambulance_stops"],
        "avg_car_waiting_time": metrics[
            "avg_car_waiting_time"
        ],
        "total_completed_vehicles": metrics[
            "total_completed_vehicles"
        ],
        "episode_reward": episode_reward,
        "steps": step_count,
        "action_0_keep": actions.count(0),
        "action_1_ns_priority": actions.count(1),
        "action_2_ew_priority": actions.count(2),
    }

    output_file = save_demo_result(result)

    env.close()

    print("\n" + "=" * 76)
    print("DQN DEMONSTRATION RESULT")
    print("=" * 76)
    print(
        f"Ambulance departure time: "
        f"{departure_time:.1f} s"
    )
    print(
        f"Ambulance travel time: "
        f"{result['ambulance_travel_time']:.2f} s"
    )
    print(
        f"Ambulance waiting time: "
        f"{result['ambulance_waiting_time']:.2f} s"
    )
    print(
        f"Ambulance stops: "
        f"{result['ambulance_stops']}"
    )
    print(
        f"Average normal-car waiting time: "
        f"{result['avg_car_waiting_time']:.2f} s"
    )
    print(
        f"Completed vehicles: "
        f"{result['total_completed_vehicles']}"
    )
    print(
        f"Total DQN reward: "
        f"{result['episode_reward']:.2f}"
    )
    print("\nDQN action usage:")
    print(
        f"  Action 0 — Keep current phase: "
        f"{result['action_0_keep']}"
    )
    print(
        f"  Action 1 — Request North-South priority: "
        f"{result['action_1_ns_priority']}"
    )
    print(
        f"  Action 2 — Request East-West priority: "
        f"{result['action_2_ew_priority']}"
    )
    print(f"\nSaved demonstration result:\n{output_file}")
    print("=" * 76)


if __name__ == "__main__":
    main()
