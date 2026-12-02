import random

from core.traffic_env import EmergencyTrafficEnv


env = EmergencyTrafficEnv(
    ambulance_departure=30,
    use_gui=False,
)

state = env.reset()

done = False
step_number = 0
total_reward = 0.0
action_counts = {0: 0, 1: 0, 2: 0}

while not done:
    action = random.choice([0, 1, 2])

    next_state, reward, done, info = env.step(action)

    total_reward += reward
    action_counts[action] += 1

    print(
        f"Step={step_number:03d} | "
        f"Action={action} | "
        f"Reward={reward:8.2f} | "
        f"Time={info['simulation_time']:6.1f} | "
        f"Phase={info['current_phase']} | "
        f"Ambulance={info['ambulance_present']}"
    )

    state = next_state
    step_number += 1

env.close()

print("\nRandom-action environment test completed.")
print(f"Total reward: {total_reward:.2f}")
print(f"Action counts: {action_counts}")
