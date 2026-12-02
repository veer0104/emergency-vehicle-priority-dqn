import csv
from pathlib import Path

import numpy as np

from agents.dqn_agent import DQNAgent
from core.traffic_env import EmergencyTrafficEnv


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_FILE = PROJECT_ROOT / "models" / "best_dqn_model.pth"
RESULTS_DIR = PROJECT_ROOT / "results" / "dqn"
OUTPUT_FILE = RESULTS_DIR / "dqn_evaluation.csv"

AMBULANCE_DEPARTURE_TIMES = [30, 90, 150, 210, 270, 330]


def get_vehicle_metrics(env):
    ambulance_travel_time = 0.0
    ambulance_waiting_time = 0.0
    ambulance_stops = 0

    normal_car_waiting_times = []

    for vehicle_id in env.completed_vehicle_ids:
        vehicle_data = env.completed_vehicle_data[vehicle_id]

        if vehicle_data["type"] == env.AMBULANCE_TYPE:
            ambulance_travel_time = vehicle_data["travel_time"]
            ambulance_waiting_time = vehicle_data["waiting_time"]
            ambulance_stops = vehicle_data["stops"]
        else:
            normal_car_waiting_times.append(vehicle_data["waiting_time"])

    average_car_waiting_time = (
        float(np.mean(normal_car_waiting_times))
        if normal_car_waiting_times
        else 0.0
    )

    return {
        "ambulance_travel_time": ambulance_travel_time,
        "ambulance_waiting_time": ambulance_waiting_time,
        "ambulance_stops": ambulance_stops,
        "avg_car_waiting_time": average_car_waiting_time,
        "total_completed_vehicles": len(env.completed_vehicle_ids),
    }


def evaluate_one_scenario(agent, ambulance_departure):
    env = EmergencyTrafficEnv(
        ambulance_departure=ambulance_departure,
        use_gui=False,
    )

    state = env.reset()
    done = False

    total_reward = 0.0
    actions = []
    steps = 0

    while not done:
        action = agent.select_action(
            state,
            training=False,
        )

        next_state, reward, done, info = env.step(action)

        total_reward += reward
        actions.append(action)
        state = next_state
        steps += 1

    metrics = get_vehicle_metrics(env)

    metrics["ambulance_departure_time"] = ambulance_departure
    metrics["episode_reward"] = total_reward
    metrics["steps"] = steps
    metrics["action_0_keep"] = actions.count(0)
    metrics["action_1_ns_priority"] = actions.count(1)
    metrics["action_2_ew_priority"] = actions.count(2)

    env.close()

    return metrics


def main():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"DQN model was not found: {MODEL_FILE}\n"
            "Run training first: python -m experiments.train_dqn"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    agent = DQNAgent(
        state_size=9,
        action_size=3,
    )

    agent.load(MODEL_FILE)
    agent.epsilon = 0.0

    results = []

    print("\nDQN EVALUATION")
    print("=" * 72)

    for departure in AMBULANCE_DEPARTURE_TIMES:
        metrics = evaluate_one_scenario(
            agent,
            ambulance_departure=departure,
        )

        results.append(metrics)

        print(
            f"Departure={departure:3d}s | "
            f"Ambulance travel={metrics['ambulance_travel_time']:6.2f}s | "
            f"Ambulance wait={metrics['ambulance_waiting_time']:6.2f}s | "
            f"Stops={metrics['ambulance_stops']:2d} | "
            f"Car wait={metrics['avg_car_waiting_time']:6.2f}s | "
            f"Completed={metrics['total_completed_vehicles']:3d} | "
            f"Reward={metrics['episode_reward']:8.2f}"
        )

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

    print("=" * 72)

    print("\nMEAN DQN PERFORMANCE")
    print(f"Mean ambulance travel time: {np.mean([r['ambulance_travel_time'] for r in results]):.2f} s")
    print(f"Mean ambulance waiting time: {np.mean([r['ambulance_waiting_time'] for r in results]):.2f} s")
    print(f"Mean ambulance stops: {np.mean([r['ambulance_stops'] for r in results]):.2f}")
    print(f"Mean normal-car waiting time: {np.mean([r['avg_car_waiting_time'] for r in results]):.2f} s")
    print(f"Mean completed vehicles: {np.mean([r['total_completed_vehicles'] for r in results]):.2f}")
    print(f"\nEvaluation saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
