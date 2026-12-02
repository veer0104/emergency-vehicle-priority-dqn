import csv
import time
from pathlib import Path

import numpy as np

from agents.dqn_agent import DQNAgent
from core.traffic_env import EmergencyTrafficEnv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_FILE = PROJECT_ROOT / "models" / "best_dqn_model.pth"
RESULTS_DIR = PROJECT_ROOT / "results" / "final"
OUTPUT_FILE = RESULTS_DIR / "dqn_unseen_gui_validation.csv"

UNSEEN_DEPARTURE_TIMES = [60, 180, 300]

GUI_DELAY_SECONDS = 0.15


def collect_metrics(env):
    ambulance_metrics = {
        "travel_time": 0.0,
        "waiting_time": 0.0,
        "stops": 0,
    }

    normal_car_waiting_times = []

    for vehicle_id in env.completed_vehicle_ids:
        data = env.completed_vehicle_data[vehicle_id]

        if data["type"] == env.AMBULANCE_TYPE:
            ambulance_metrics["travel_time"] = data["travel_time"]
            ambulance_metrics["waiting_time"] = data["waiting_time"]
            ambulance_metrics["stops"] = data["stops"]
        else:
            normal_car_waiting_times.append(data["waiting_time"])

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
        "total_completed_vehicles": len(env.completed_vehicle_ids),
    }


def run_one_validation(agent, departure_time):
    env = EmergencyTrafficEnv(
        ambulance_departure=departure_time,
        use_gui=True,
    )

    state = env.reset()
    done = False

    actions = []
    episode_reward = 0.0
    step_count = 0

    print("\n" + "=" * 72)
    print(f"GUI VALIDATION: Ambulance departure time = {departure_time} seconds")
    print("=" * 72)
    print("SUMO-GUI should open now.")
    print("Watch the ambulance approach from North to South.")
    print("Close the SUMO window only after this scenario finishes.\n")

    while not done:
        action = agent.select_action(
            state,
            training=False,
        )

        next_state, reward, done, info = env.step(action)

        actions.append(action)
        episode_reward += reward
        step_count += 1

        if info["ambulance_present"]:
            print(
                f"Time={info['simulation_time']:6.1f}s | "
                f"Action={action} | "
                f"Phase={info['current_phase']} | "
                f"Reward={reward:8.2f} | "
                "Ambulance active"
            )

        state = next_state

        time.sleep(GUI_DELAY_SECONDS)

    metrics = collect_metrics(env)

    metrics["ambulance_departure_time"] = departure_time
    metrics["episode_reward"] = episode_reward
    metrics["steps"] = step_count
    metrics["action_0_keep"] = actions.count(0)
    metrics["action_1_ns_priority"] = actions.count(1)
    metrics["action_2_ew_priority"] = actions.count(2)

    env.close()

    return metrics


def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_FILE}\n"
            "Train the DQN before running validation."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    agent = DQNAgent(
        state_size=9,
        action_size=3,
    )

    agent.load(MODEL_FILE)

    agent.epsilon = 0.0

    results = []

    print("\nFINAL DQN GENERALIZATION VALIDATION")
    print("Unseen ambulance departure times:", UNSEEN_DEPARTURE_TIMES)
    print("DQN exploration is disabled: epsilon = 0.0")

    for departure_time in UNSEEN_DEPARTURE_TIMES:
        metrics = run_one_validation(
            agent,
            departure_time,
        )

        results.append(metrics)

        print("\nScenario result:")
        print(
            f"Departure: {departure_time}s | "
            f"Ambulance travel: {metrics['ambulance_travel_time']:.2f}s | "
            f"Ambulance wait: {metrics['ambulance_waiting_time']:.2f}s | "
            f"Stops: {metrics['ambulance_stops']} | "
            f"Normal-car wait: {metrics['avg_car_waiting_time']:.2f}s | "
            f"Completed: {metrics['total_completed_vehicles']} | "
            f"Reward: {metrics['episode_reward']:.2f}"
        )

        print("\nThe next GUI scenario will start in 3 seconds.")
        time.sleep(3)

    fieldnames = [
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

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 72)
    print("UNSEEN-SCENARIO VALIDATION SUMMARY")
    print("=" * 72)

    print(
        f"Mean ambulance travel time: "
        f"{np.mean([r['ambulance_travel_time'] for r in results]):.2f} s"
    )

    print(
        f"Mean ambulance waiting time: "
        f"{np.mean([r['ambulance_waiting_time'] for r in results]):.2f} s"
    )

    print(
        f"Mean ambulance stops: "
        f"{np.mean([r['ambulance_stops'] for r in results]):.2f}"
    )

    print(
        f"Mean normal-car waiting time: "
        f"{np.mean([r['avg_car_waiting_time'] for r in results]):.2f} s"
    )

    print(
        f"Mean completed vehicles: "
        f"{np.mean([r['total_completed_vehicles'] for r in results]):.2f}"
    )

    print(f"\nResults saved to:\n{OUTPUT_FILE}")
    print("\nFinal GUI validation completed.")


if __name__ == "__main__":
    main()
