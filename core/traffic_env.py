import re
from pathlib import Path

import numpy as np
import traci


class EmergencyTrafficEnv:
    TLS_ID = "J"

    NS_GREEN_PHASE = 0
    NS_YELLOW_PHASE = 1
    EW_GREEN_PHASE = 2
    EW_YELLOW_PHASE = 3

    AMBULANCE_TYPE = "ambulance"
    AMBULANCE_APPROACH = "N2J"

    CONTROL_INTERVAL = 5
    MIN_GREEN_TIME = 10.0

    def __init__(self, ambulance_departure=30, use_gui=False):
        self.project_root = Path(__file__).resolve().parent.parent
        self.scenario_dir = self.project_root / "scenario"

        self.config_file = self.scenario_dir / "simulation.sumocfg"
        self.original_route_file = self.scenario_dir / "routes.rou.xml"
        self.temp_route_file = self.scenario_dir / "routes_rl.rou.xml"

        self.ambulance_departure = ambulance_departure
        self.use_gui = use_gui

        self.ambulance_cleared = False
        self.previous_ambulance_id = None

        self.vehicle_entry_times = {}
        self.vehicle_last_stop_state = {}
        self.vehicle_stop_counts = {}
        self.vehicle_last_data = {}
        self.completed_vehicle_data = {}
        self.completed_vehicle_ids = []

    def _create_route_file(self):
        text = self.original_route_file.read_text(encoding="utf-8")

        pattern = (
            r'(<vehicle\s+id="ambulance_001"[\s\S]*?\bdepart=")'
            r'[^"]+("[\s\S]*?/>)'
        )

        replacement = rf"\g<1>{self.ambulance_departure:g}\g<2>"

        updated, count = re.subn(
            pattern,
            replacement,
            text,
            count=1,
        )

        if count != 1:
            raise RuntimeError(
                "Could not update ambulance_001 departure time "
                "in routes.rou.xml"
            )

        self.temp_route_file.write_text(
            updated,
            encoding="utf-8",
        )

    def _reset_vehicle_tracking(self):
        self.vehicle_entry_times = {}
        self.vehicle_last_stop_state = {}
        self.vehicle_stop_counts = {}
        self.vehicle_last_data = {}
        self.completed_vehicle_data = {}
        self.completed_vehicle_ids = []

    def _track_vehicle_data(self):
        current_time = traci.simulation.getTime()

        for vehicle_id in traci.simulation.getDepartedIDList():
            self.vehicle_entry_times[vehicle_id] = current_time
            self.vehicle_last_stop_state[vehicle_id] = False
            self.vehicle_stop_counts[vehicle_id] = 0

        active_vehicle_ids = traci.vehicle.getIDList()

        for vehicle_id in active_vehicle_ids:
            if vehicle_id not in self.vehicle_entry_times:
                self.vehicle_entry_times[vehicle_id] = current_time
                self.vehicle_last_stop_state[vehicle_id] = False
                self.vehicle_stop_counts[vehicle_id] = 0

            speed = traci.vehicle.getSpeed(vehicle_id)
            is_stopped = speed < 0.1

            if (
                is_stopped
                and not self.vehicle_last_stop_state.get(
                    vehicle_id,
                    False,
                )
            ):
                self.vehicle_stop_counts[vehicle_id] = (
                    self.vehicle_stop_counts.get(vehicle_id, 0) + 1
                )

            self.vehicle_last_stop_state[vehicle_id] = is_stopped

            self.vehicle_last_data[vehicle_id] = {
                "type": traci.vehicle.getTypeID(vehicle_id),
                "waiting_time": (
                    traci.vehicle.getAccumulatedWaitingTime(vehicle_id)
                ),
            }

        for vehicle_id in traci.simulation.getArrivedIDList():
            if vehicle_id not in self.vehicle_entry_times:
                continue

            last_data = self.vehicle_last_data.get(
                vehicle_id,
                {
                    "type": "unknown",
                    "waiting_time": 0.0,
                },
            )

            self.completed_vehicle_data[vehicle_id] = {
                "type": last_data["type"],
                "travel_time": (
                    current_time - self.vehicle_entry_times[vehicle_id]
                ),
                "waiting_time": last_data["waiting_time"],
                "stops": self.vehicle_stop_counts.get(vehicle_id, 0),
            }

            self.completed_vehicle_ids.append(vehicle_id)

    def reset(self):
        self.close()
        self._create_route_file()

        sumo_binary = "sumo-gui" if self.use_gui else "sumo"

        command = [
            sumo_binary,
            "-c",
            str(self.config_file),
            "--route-files",
            str(self.temp_route_file),
            "--no-step-log",
            "true",
        ]

        traci.start(command)

        self.ambulance_cleared = False
        self.previous_ambulance_id = None
        self._reset_vehicle_tracking()

        return self.get_state()

    def find_ambulance(self):
        for vehicle_id in traci.vehicle.getIDList():
            if traci.vehicle.getTypeID(vehicle_id) == self.AMBULANCE_TYPE:
                return vehicle_id

        return None

    def ambulance_distance(self, ambulance_id):
        road_id = traci.vehicle.getRoadID(ambulance_id)

        if road_id != self.AMBULANCE_APPROACH:
            return 0.0

        lane_id = traci.vehicle.getLaneID(ambulance_id)
        lane_length = traci.lane.getLength(lane_id)
        lane_position = traci.vehicle.getLanePosition(ambulance_id)

        return max(0.0, lane_length - lane_position)

    def approach_queue(self, approach_edges):
        queue = 0

        for edge_id in approach_edges:
            lane_count = traci.edge.getLaneNumber(edge_id)

            for lane_index in range(lane_count):
                lane_id = f"{edge_id}_{lane_index}"

                queue += traci.lane.getLastStepHaltingNumber(
                    lane_id
                )

        return queue

    def approach_waiting_time(self, approach_edges):
        waiting_time = 0.0

        for vehicle_id in traci.vehicle.getIDList():
            if traci.vehicle.getRoadID(vehicle_id) in approach_edges:
                waiting_time += (
                    traci.vehicle.getAccumulatedWaitingTime(vehicle_id)
                )

        return waiting_time

    def get_state(self):
        ns_edges = ["N2J", "S2J"]
        ew_edges = ["E2J", "W2J"]

        ns_queue = self.approach_queue(ns_edges)
        ew_queue = self.approach_queue(ew_edges)

        ns_waiting = self.approach_waiting_time(ns_edges)
        ew_waiting = self.approach_waiting_time(ew_edges)

        current_phase = traci.trafficlight.getPhase(self.TLS_ID)

        phase_elapsed = traci.trafficlight.getSpentDuration(
            self.TLS_ID
        )

        ambulance_id = self.find_ambulance()

        ambulance_present = 1.0 if ambulance_id else 0.0
        ambulance_direction = 0.0
        ambulance_distance = 0.0

        if ambulance_id:
            road_id = traci.vehicle.getRoadID(ambulance_id)

            if road_id == self.AMBULANCE_APPROACH:
                ambulance_direction = 1.0

                ambulance_distance = self.ambulance_distance(
                    ambulance_id
                )

        state = np.array(
            [
                min(ns_queue / 30.0, 1.0),
                min(ew_queue / 30.0, 1.0),
                min(ns_waiting / 300.0, 1.0),
                min(ew_waiting / 300.0, 1.0),
                current_phase / 3.0,
                min(phase_elapsed / 60.0, 1.0),
                ambulance_present,
                ambulance_direction,
                min(ambulance_distance / 200.0, 1.0),
            ],
            dtype=np.float32,
        )

        return state

    def _request_phase(self, action):
        current_phase = traci.trafficlight.getPhase(self.TLS_ID)

        phase_elapsed = traci.trafficlight.getSpentDuration(
            self.TLS_ID
        )

        if action == 0:
            return

        if phase_elapsed < self.MIN_GREEN_TIME:
            return

        if action == 1:
            if current_phase == self.EW_GREEN_PHASE:
                traci.trafficlight.setPhase(
                    self.TLS_ID,
                    self.EW_YELLOW_PHASE,
                )

        elif action == 2:
            if current_phase == self.NS_GREEN_PHASE:
                traci.trafficlight.setPhase(
                    self.TLS_ID,
                    self.NS_YELLOW_PHASE,
                )

    def _calculate_reward(self, ambulance_id_before_step):
        ns_edges = ["N2J", "S2J"]
        ew_edges = ["E2J", "W2J"]

        total_queue = (
            self.approach_queue(ns_edges)
            + self.approach_queue(ew_edges)
        )

        normal_waiting_time = 0.0
        ambulance_waiting_time = 0.0

        for vehicle_id in traci.vehicle.getIDList():
            waiting_time = traci.vehicle.getAccumulatedWaitingTime(
                vehicle_id
            )

            if (
                traci.vehicle.getTypeID(vehicle_id)
                == self.AMBULANCE_TYPE
            ):
                ambulance_waiting_time += waiting_time
            else:
                normal_waiting_time += waiting_time

        reward = (
            -2.0 * ambulance_waiting_time
            -0.01 * normal_waiting_time
            -0.2 * total_queue
        )

        ambulance_id_after_step = self.find_ambulance()

        if (
            ambulance_id_before_step is not None
            and ambulance_id_after_step is None
            and not self.ambulance_cleared
        ):
            reward += 20.0
            self.ambulance_cleared = True

        return reward

    def step(self, action):
        ambulance_before = self.find_ambulance()

        self._request_phase(action)

        for _ in range(self.CONTROL_INTERVAL):
            if traci.simulation.getMinExpectedNumber() <= 0:
                break

            traci.simulationStep()
            self._track_vehicle_data()

        next_state = self.get_state()

        reward = self._calculate_reward(
            ambulance_before
        )

        done = traci.simulation.getMinExpectedNumber() <= 0

        info = {
            "simulation_time": traci.simulation.getTime(),
            "ambulance_present": bool(self.find_ambulance()),
            "current_phase": traci.trafficlight.getPhase(
                self.TLS_ID
            ),
        }

        return next_state, reward, done, info

    def close(self):
        try:
            traci.close()
        except Exception:
            pass

        if self.temp_route_file.exists():
            self.temp_route_file.unlink()
