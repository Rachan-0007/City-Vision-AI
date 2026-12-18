"""Tests for simulator.vehicles and simulator.traffic_sim."""

import time

import numpy as np
import pytest

import config
from simulator.plate_generator import validate_plate
from simulator.traffic_sim import TrafficSimulator


def test_all_three_cameras_initialized():
    sim = TrafficSimulator(seed=10)
    states = sim.get_all_states()

    assert set(states.keys()) == {"CAM-01", "CAM-02", "CAM-03"}
    for cam_id, state in states.items():
        assert state["camera_id"] == cam_id
        assert state["vehicle_count"] > 0


def test_vehicles_and_unique_ids():
    sim = TrafficSimulator(seed=42)
    all_ids: list[str] = []

    for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
        vehicles = sim.get_camera_vehicles(cam_id)
        assert len(vehicles) > 0
        for veh in vehicles:
            all_ids.append(veh["vehicle_id"])
            assert veh["vehicle_type"] in config.VEHICLE_CATEGORIES
            assert validate_plate(veh["plate_number"]) is True
            assert veh["camera_id"] == cam_id

    assert len(all_ids) == len(set(all_ids))


def test_positions_update_and_ids_remain_consistent():
    sim = TrafficSimulator(seed=7)
    before = {v["vehicle_id"]: v["x"] for v in sim.get_camera_vehicles("CAM-01")}

    sim.update(steps=1)
    after = {v["vehicle_id"]: v["x"] for v in sim.get_camera_vehicles("CAM-01")}

    common_ids = set(before.keys()) & set(after.keys())
    assert len(common_ids) > 0
    for vid in common_ids:
        assert before[vid] != after[vid]


def test_change_traffic_condition():
    sim = TrafficSimulator(seed=15)
    sim.set_traffic_condition("HEAVY", camera_id="CAM-01")
    assert sim.get_camera_state("CAM-01")["condition"] == "HEAVY"

    sim.set_traffic_condition("LOW")
    for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
        assert sim.get_camera_state(cam_id)["condition"] == "LOW"

    with pytest.raises(ValueError):
        sim.set_traffic_condition("EXTREME", camera_id="CAM-01")


def test_opencv_frames_generated_and_change():
    sim = TrafficSimulator(seed=99)
    frame_before = sim.get_camera_frame("CAM-02")

    assert isinstance(frame_before, np.ndarray)
    assert frame_before.shape == (450, 800, 3)
    assert frame_before.dtype == np.uint8

    sim.update(steps=5)
    frame_after = sim.get_camera_frame("CAM-02")
    assert not np.array_equal(frame_before, frame_after)


def test_reproducible_with_fixed_seed():
    sim_a = TrafficSimulator(seed=1234)
    sim_b = TrafficSimulator(seed=1234)

    assert sim_a.get_camera_vehicles("CAM-01") == sim_b.get_camera_vehicles("CAM-01")
    sim_a.update(steps=10)
    sim_b.update(steps=10)
    assert sim_a.get_camera_vehicles("CAM-03") == sim_b.get_camera_vehicles("CAM-03")


def test_start_and_stop_background_loop():
    sim = TrafficSimulator(seed=21)
    initial_frames = sim.get_camera_state("CAM-01")["frame_count"]

    sim.start(interval_seconds=0.02)
    assert sim.is_running is True
    time.sleep(0.08)
    sim.stop()

    assert sim.is_running is False
    assert sim.get_camera_state("CAM-01")["frame_count"] > initial_frames


def test_plate_retains_consistent_vehicle_type_across_all_cameras():
    stolen_types = {
        "KA 01 AB 1042": "car",
        "KA 05 MJ 4821": "bike",
        "TN 09 GH 6128": "bus",
        "KL 11 ZN 7416": "truck",
        "KA 03 EF 7730": "auto_rickshaw",
    }
    sim = TrafficSimulator(
        seed=55,
        test_stolen_plates=list(stolen_types.keys()),
        test_stolen_vehicles=stolen_types,
    )

    seen_types: dict[str, set[str]] = {}
    for _ in range(180):
        sim.update(steps=1)
        for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
            for veh in sim.get_camera_vehicles(cam_id):
                seen_types.setdefault(veh["plate_number"], set()).add(veh["vehicle_type"])
                if veh["plate_number"] in stolen_types:
                    assert veh["vehicle_type"] == stolen_types[veh["plate_number"]]

    # Every plate observed in simulation must have exactly one vehicle_type
    assert len(seen_types) > 0
    for plate, types in seen_types.items():
        assert len(types) == 1, f"Plate {plate} had inconsistent types: {types}"
