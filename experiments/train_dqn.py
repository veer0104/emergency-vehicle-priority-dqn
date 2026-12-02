import csv
import random
from pathlib import Path

import numpy as np
import torch

from agents.dqn_agent import DQNAgent
from core.traffic_env import EmergencyTrafficEnv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results" / "dqn"

MODEL_FILE = MODELS_DIR / "best_dqn_model.pth"
LOG_FILE = RESULTS_DIR / "training_log.csv"

EPISODES = 250
AMBULANCE_DEPARTURE_OPTIONS = [30, 90, 150, 210, 270, 330]
RANDOM_SEED = 42


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    set_random_seed(RANDOM_SEED)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    agent = DQNAgent(
        state_size=9,
        action_size=3,
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.985,
        batch_size=64,
        replay_capacity=10000,
        target_update_frequency=10,
    )

    best_reward = float("-inf")
    recent_rewards = []

    with open(LOG_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "episode",
            "ambulance_departure_time",
            "episode_reward",
            "steps",
            "epsilon",
            "mean_loss",
            "recent_mean_reward",
        ])

        for episode in range(1, EPISODES + 1):
            ambulance_departure = random.choice(
                AMBULANCE_DEPARTURE_OPTIONS
            )

            env = EmergencyTrafficEnv(
                ambulance_departure=ambulance_departure,
                use_gui=False,
            )

            state = env.reset()
            done = False

            episode_reward = 0.0
            losses = []
            steps = 0

            while not done:
                action = agent.select_action(
                    state,
                    training=True,
                )

                next_state, reward, done, info = env.step(action)

                agent.remember(
                    state,
                    action,
                    reward,
                    next_state,
                    done,
                )

                loss = agent.learn()

                if loss is not None:
                    losses.append(loss)

                state = next_state
                episode_reward += reward
                steps += 1

            env.close()

            agent.decay_epsilon()

            if episode % agent.target_update_frequency == 0:
                agent.update_target_network()

            recent_rewards.append(episode_reward)

            if len(recent_rewards) > 20:
                recent_rewards.pop(0)

            recent_mean_reward = float(np.mean(recent_rewards))
            mean_loss = float(np.mean(losses)) if losses else 0.0

            writer.writerow([
                episode,
                ambulance_departure,
                round(episode_reward, 4),
                steps,
                round(agent.epsilon, 4),
                round(mean_loss, 6),
                round(recent_mean_reward, 4),
            ])

            print(
                f"Episode {episode:03d}/{EPISODES} | "
                f"Departure={ambulance_departure:3d}s | "
                f"Reward={episode_reward:9.2f} | "
                f"RecentMean={recent_mean_reward:9.2f} | "
                f"Epsilon={agent.epsilon:.3f} | "
                f"Loss={mean_loss:.5f}"
            )

            if recent_mean_reward > best_reward:
                best_reward = recent_mean_reward
                agent.save(MODEL_FILE)

    print("\nTraining complete.")
    print(f"Best rolling mean reward: {best_reward:.2f}")
    print(f"Model saved to: {MODEL_FILE}")
    print(f"Training log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()
