from core.traffic_env import EmergencyTrafficEnv


env = EmergencyTrafficEnv(
    ambulance_departure=30,
    use_gui=True,
)

state = env.reset()

print("Initial state:", state)
print("State size:", len(state))

done = False
step_number = 0

while not done:
    action = 0

    if state[6] == 1 and state[8] < 0.60:
        action = 1

    next_state, reward, done, info = env.step(action)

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
print("Environment test completed.")
