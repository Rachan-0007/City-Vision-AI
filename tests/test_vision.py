"""Tests for vision.detector and vision.tracker."""

import numpy as np

import config
from simulator.traffic_sim import TrafficSimulator
from vision.detector import VehicleDetector
from vision.tracker import CentroidTracker, MultiCameraVision, process_frame


def test_detect_vehicles_in_simulator_frame():
    sim = TrafficSimulator(seed=42)
    detector = VehicleDetector()

    frame = sim.get_camera_frame("CAM-01")
    detections = detector.detect(frame)

    assert len(detections) > 0
    for det in detections:
        x, y, w, h = det["bbox"]
        cx, cy = det["centroid"]
        assert w > 0 and h > 0
        assert x <= cx <= x + w
        assert y <= cy <= y + h
        assert det["vehicle_type"] in config.VEHICLE_CATEGORIES


def test_empty_frame_handling():
    detector = VehicleDetector()
    tracker = CentroidTracker()

    assert detector.detect(np.zeros((0, 0, 3), dtype=np.uint8)) == []
    assert detector.detect(None) == []  # type: ignore[arg-type]

    res = process_frame(np.zeros((0, 0, 3), dtype=np.uint8), detector, tracker)
    assert res["detections"] == []
    assert res["tracks"] == []
    assert res["vehicle_count"] == 0


def test_tracker_maintains_id_and_registers_new_object():
    tracker = CentroidTracker(max_disappeared=3, max_distance=50.0)

    # Frame 1: one vehicle
    t1 = tracker.update(
        [{"bbox": (100, 150, 70, 35), "centroid": (135, 167), "vehicle_type": "car"}]
    )
    assert len(t1) == 1
    first_id = t1[0]["track_id"]
    assert first_id.startswith("TRACK-")

    # Frame 2: same vehicle moved slightly + a new second vehicle appears
    t2 = tracker.update(
        [
            {"bbox": (110, 150, 70, 35), "centroid": (145, 167), "vehicle_type": "car"},
            {"bbox": (300, 220, 44, 22), "centroid": (322, 231), "vehicle_type": "bike"},
        ]
    )
    assert len(t2) == 2
    ids_by_type = {t["vehicle_type"]: t["track_id"] for t in t2}
    assert ids_by_type["car"] == first_id
    assert ids_by_type["bike"] != first_id


def test_tracker_temporary_disappearance_and_expiration():
    tracker = CentroidTracker(max_disappeared=2, max_distance=50.0)

    t1 = tracker.update(
        [{"bbox": (100, 150, 70, 35), "centroid": (135, 167), "vehicle_type": "car"}]
    )
    track_id = t1[0]["track_id"]

    # Missing for 2 frames -> still remembered in tracker.tracks
    assert tracker.update([]) == []
    assert track_id in tracker.tracks
    assert tracker.update([]) == []
    assert track_id in tracker.tracks

    # Reappears on next frame -> keeps the same TRACK ID
    t_reappear = tracker.update(
        [{"bbox": (115, 150, 70, 35), "centroid": (150, 167), "vehicle_type": "car"}]
    )
    assert t_reappear[0]["track_id"] == track_id

    # Missing for 3 consecutive frames (> max_disappeared=2) -> expired and removed
    tracker.update([])
    tracker.update([])
    tracker.update([])
    assert track_id not in tracker.tracks


def test_consecutive_simulator_frames_and_multicamera_independence():
    sim = TrafficSimulator(seed=77)
    vision = MultiCameraVision()

    # Run 2 consecutive ticks on all 3 cameras
    results_t0 = {}
    for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
        raw = sim.get_camera_frame(cam_id)
        raw_copy = raw.copy()
        res = vision.process_camera_frame(cam_id, raw)
        # Original frame is not mutated
        assert np.array_equal(raw, raw_copy)
        assert res["frame"].shape == raw.shape
        assert res["vehicle_count"] > 0
        # Tracking IDs are distinct from simulator VEH-* IDs
        for trk in res["tracks"]:
            assert trk["track_id"].startswith("TRACK-")
        results_t0[cam_id] = {t["track_id"] for t in res["tracks"]}

    sim.update(steps=1)
    for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
        res_t1 = vision.process_camera_frame(cam_id, sim.get_camera_frame(cam_id))
        ids_t1 = {t["track_id"] for t in res_t1["tracks"]}
        # At least some tracked IDs persist from t0 to t1
        assert len(results_t0[cam_id] & ids_t1) > 0
