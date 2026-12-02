import argparse
import os

import traci


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENARIO_DIR = os.path.join(PROJECT_ROOT, "scenario")
DEFAULT_CONFIG_FILE = os.path.join(SCENARIO_DIR, "simulation.sumocfg")

TLS_ID = "J"
AMBULANCE_TYPE = "ambulance"
AMBULANCE_APPROACH = "N2J"

NS_GREEN_PHASE = 0
EW_GREEN_PHASE = 2
EW_YELLOW_PHASE = 3

PRIORITY_DISTANCE = 120.0
MIN_GREEN_TIME = 10.0


def find_approaching_ambulance():
    for vehicle_id in traci.vehicle.getIDList():
        if (
            traci.vehicle.getTypeID(vehicle_id) == AMBULANCE_TYPE
            and traci.vehicle.getRoadID(vehicle_id) == AMBULANCE_APPROACH
        ):
            return vehicle_id
    return None


def distance_to_junction(vehicle_id):
    lane_id = traci.vehicle.getLaneID(vehicle_id)
    return traci.lane.getLength(lane_id) - traci.vehicle.getLanePosition(vehicle_id)


def request_ns_priority():
    current_phase = traci.trafficlight.getPhase(TLS_ID)
    phase_elapsed = traci.trafficlight.getSpentDuration(TLS_ID)

    if current_phase == NS_GREEN_PHASE:
        return "NS green already active"

    if current_phase == EW_GREEN_PHASE and phase_elapsed >= MIN_GREEN_TIME:
        traci.trafficlight.setPhase(TLS_ID, EW_YELLOW_PHASE)
        return "Requested EW yellow; NS green will follow"

    if current_phase == EW_GREEN_PHASE:
        return "Waiting for minimum EW green time"

    return "Waiting for safe phase transition"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--route-file",
        required=True,
        help="Temporary route file created for this experiment",
    )
    parser.add_argument(
        "--tripinfo-output",
        required=True,
        help="Where to save SUMO tripinfo XML output",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Open SUMO-GUI for visual demonstration",
    )
    args = parser.parse_args()

    sumo_binary = "sumo-gui" if args.gui else "sumo"

    command = [
        sumo_binary,
        "-c",
        DEFAULT_CONFIG_FILE,
        "--route-files",
        args.route_file,
        "--tripinfo-output",
        args.tripinfo_output,
        "--tripinfo-output.write-unfinished",
        "true",
        "--no-step-log",
        "true",
    ]

    traci.start(command)

    priority_triggered = False
    ambulance_cleared = False

    while traci.simulation.getMinExpectedNumber() > 0:
        traci.simulationStep()

        ambulance_id = find_approaching_ambulance()

        if ambulance_id is not None and not ambulance_cleared:
            distance = distance_to_junction(ambulance_id)

            if distance <= PRIORITY_DISTANCE:
                message = request_ns_priority()

                if not priority_triggered:
                    print(
                        f"Priority triggered: {ambulance_id}, "
                        f"distance={distance:.1f} m, {message}"
                    )
                    priority_triggered = True

        if priority_triggered and ambulance_id is None and not ambulance_cleared:
            print("Ambulance passed Junction J. Returning to normal cycle.")
            ambulance_cleared = True

    traci.close()


if __name__ == "__main__":
    main()
