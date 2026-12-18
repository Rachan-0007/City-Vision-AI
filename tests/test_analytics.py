"""Tests for analytics.vehicle_count, traffic_density, congestion, and engine."""

import numpy as np
import pytest

import config
from analytics.congestion import CongestionClassifier
from analytics.engine import TrafficAnalyticsEngine
from analytics.traffic_density import TrafficDensityCalculator
from analytics.vehicle_count import VehicleCounter
from simulator.traffic_sim import TrafficSimulator
from vision.tracker import MultiCameraVision


def test_vehicle_counter_unique_ids_and_distribution():
    counter = VehicleCounter()

    frame1_tracks = [
        {"track_id": "TRACK-0001", "vehicle_type": "car"},
        {"track_id": "TRACK-0002", "vehicle_type": "bike"},
    ]
    res1 = counter.update("CAM-01", frame1_tracks)
    assert res1["current_count"] == 2
    assert res1["cumulative_count"] == 2
    assert res1["current_distribution"]["car"] == 1
    assert res1["current_distribution"]["bike"] == 1
    assert set(res1["current_distribution"].keys()) == set(config.VEHICLE_CATEGORIES)

    # Frame 2: TRACK-0001 persists (must not double-count), TRACK-0003 is new
    frame2_tracks = [
        {"track_id": "TRACK-0001", "vehicle_type": "car"},
        {"track_id": "TRACK-0003", "vehicle_type": "bus"},
    ]
    res2 = counter.update("CAM-01", frame2_tracks)
    assert res2["current_count"] == 2
    assert res2["cumulative_count"] == 3
    assert res2["cumulative_distribution"]["car"] == 1
    assert res2["cumulative_distribution"]["bike"] == 1
    assert res2["cumulative_distribution"]["bus"] == 1


def test_roi_filtering_and_occupancy_calculation():
    calc = TrafficDensityCalculator(default_roi=(0, 100, 200, 200), ref_vehicles=10, ref_occupancy_pct=20.0)
    frame = np.zeros((300, 300, 3), dtype=np.uint8)
    # ROI area = 200 * 100 = 20,000 px^2

    tracks = [
        # Inside ROI: 50x40 = 2,000 px^2 (10% occupancy)
        {"track_id": "TRACK-0001", "bbox": (20, 120, 50, 40), "centroid": (45, 140), "vehicle_type": "car"},
        # Outside ROI (y=30 < 100): must be excluded
        {"track_id": "TRACK-0002", "bbox": (20, 10, 50, 40), "centroid": (45, 30), "vehicle_type": "car"},
    ]
    res = calc.calculate("CAM-01", frame, tracks)
    assert res["roi_area"] == 20000
    assert res["roi_vehicle_count"] == 1
    assert res["occupancy_pct"] == 10.0
    assert res["density_score"] > 0.0


def test_empty_frame_and_zero_area_roi_safety():
    calc = TrafficDensityCalculator()
    empty = np.zeros((0, 0, 3), dtype=np.uint8)

    res_empty = calc.calculate("CAM-01", empty, [])
    assert res_empty["roi_area"] == 0
    assert res_empty["roi_vehicle_count"] == 0
    assert res_empty["occupancy_pct"] == 0.0
    assert res_empty["density_score"] == 0.0

    valid_frame = np.zeros((450, 800, 3), dtype=np.uint8)
    res_zero_roi = calc.calculate("CAM-01", valid_frame, [], roi=(100, 100, 100, 100))
    assert res_zero_roi["roi_area"] == 0
    assert res_zero_roi["density_score"] == 0.0


def test_congestion_classification_levels():
    classifier = CongestionClassifier(low_max=35.0, moderate_max=65.0)

    assert classifier.classify(0.0)["congestion_category"] == "LOW"
    assert classifier.classify(34.9)["congestion_category"] == "LOW"
    assert classifier.classify(35.0)["congestion_category"] == "MODERATE"
    assert classifier.classify(65.0)["congestion_category"] == "MODERATE"
    assert classifier.classify(65.1)["congestion_category"] == "HEAVY"
    assert classifier.classify(100.0)["congestion_category"] == "HEAVY"

    with pytest.raises(ValueError):
        CongestionClassifier(low_max=70.0, moderate_max=50.0)


def test_independent_three_camera_analytics_and_history():
    sim = TrafficSimulator(seed=55)
    sim.set_traffic_condition("LOW", camera_id="CAM-03")
    sim.set_traffic_condition("HEAVY", camera_id="CAM-02")

    vision = MultiCameraVision()
    engine = TrafficAnalyticsEngine(history_limit=10)

    for step_idx in range(3):
        sim.update(steps=1)
        for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
            frame = sim.get_camera_frame(cam_id)
            vis_res = vision.process_camera_frame(cam_id, frame)
            analytics = engine.process(
                cam_id,
                frame,
                vis_res,
                timestamp=f"2026-12-08T17:00:0{step_idx}+00:00",
            )
            assert analytics["camera_id"] == cam_id
            assert analytics["congestion_category"] in ("LOW", "MODERATE", "HEAVY")
            assert analytics["cumulative_unique_count"] >= analytics["current_vehicle_count"]

    # History stored independently per camera
    for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
        hist = engine.get_history(cam_id)
        assert len(hist) == 3
        assert hist[-1] == engine.get_latest(cam_id)
        assert [h["timestamp"] for h in hist] == [
            "2026-12-08T17:00:00+00:00",
            "2026-12-08T17:00:01+00:00",
            "2026-12-08T17:00:02+00:00",
        ]

    # HEAVY camera (CAM-02) should have higher density score than LOW camera (CAM-03)
    assert engine.get_latest("CAM-02")["density_score"] > engine.get_latest("CAM-03")["density_score"]
