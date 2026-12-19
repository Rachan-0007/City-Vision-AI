"""Tests for vision.anpr (preprocessing, OCR, fallback, DB matching, alerts)."""

import cv2
import numpy as np

from database.db_manager import DatabaseManager
from simulator.traffic_sim import TrafficSimulator
from vision.anpr import (
    ANPRPipeline,
    ANPRProcessor,
    extract_plate_crop,
    preprocess_plate_image,
)
from vision.tracker import MultiCameraVision


def test_plate_preprocessing_and_crop():
    # Empty crop handled safely
    empty = preprocess_plate_image(np.zeros((0, 0, 3), dtype=np.uint8))
    assert empty.size == 0

    # Valid BGR crop is converted to 2D binary/grayscale and upscaled
    crop = np.full((16, 104, 3), 245, dtype=np.uint8)
    cv2.putText(crop, "KA 01 AB 1042", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (15, 15, 15), 1)
    processed = preprocess_plate_image(crop, scale=3)
    assert processed.ndim == 2
    assert processed.shape == (48, 312)

    # Extract crop below vehicle bounding box
    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    extracted = extract_plate_crop(frame, (200, 150, 76, 36))
    assert extracted.shape == (24, 112, 3)


def test_ocr_unavailable_and_synthetic_fallback_labelling():
    blank_crop = np.full((20, 100, 3), 245, dtype=np.uint8)

    # OCR disabled and fallback disabled -> UNREADABLE
    strict_anpr = ANPRProcessor(enable_ocr=False, allow_synthetic_fallback=False)
    res_unreadable = strict_anpr.recognize_plate(blank_crop, simulated_plate="KA 01 AB 1042")
    assert res_unreadable["plate_number"] is None
    assert res_unreadable["status"] == "UNREADABLE"
    assert res_unreadable["recognition_method"] == "ocr_unavailable"
    assert res_unreadable["is_synthetic_fallback"] is False

    # OCR disabled and fallback enabled -> explicitly labelled SIMULATED_FALLBACK
    fallback_anpr = ANPRProcessor(enable_ocr=False, allow_synthetic_fallback=True)
    res_fb = fallback_anpr.recognize_plate(blank_crop, simulated_plate="ka01ab1042")
    assert res_fb["plate_number"] == "KA 01 AB 1042"
    assert res_fb["status"] == "SIMULATED_FALLBACK"
    assert res_fb["recognition_method"] == "synthetic_fallback"
    assert res_fb["is_synthetic_fallback"] is True
    assert res_fb["confidence"] is None


def test_real_easyocr_on_synthetic_plate_image():
    # Render a clean synthetic plate image and run actual EasyOCR without fallback
    plate_img = np.full((40, 220, 3), 245, dtype=np.uint8)
    cv2.putText(plate_img, "KA 01 AB 1042", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 15, 15), 2)

    anpr = ANPRProcessor(enable_ocr=True, allow_synthetic_fallback=False)
    res = anpr.recognize_plate(plate_img)

    assert res["status"] == "RECOGNIZED"
    assert res["recognition_method"] == "easyocr"
    assert res["is_synthetic_fallback"] is False
    assert res["plate_number"] == "KA 01 AB 1042"
    assert isinstance(res["confidence"], float) and res["confidence"] > 0.0


def test_stolen_matching_normal_status_and_duplicate_alert_prevention(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "anpr_test.db")
    anpr = ANPRProcessor(enable_ocr=False, allow_synthetic_fallback=True)
    pipeline = ANPRPipeline(db_manager=db, anpr=anpr, alert_cooldown_seconds=30.0)

    frame = np.zeros((450, 800, 3), dtype=np.uint8)
    tracks = [
        {"track_id": "TRACK-0001", "bbox": (100, 150, 76, 36)},
        {"track_id": "TRACK-0002", "bbox": (300, 150, 76, 36)},
    ]
    sim_plates = {
        "TRACK-0001": "KA 01 AB 1042",  # Seeded synthetic stolen plate
        "TRACK-0002": "KA 99 ZZ 4321",  # Normal non-stolen plate
    }

    # First check at t=100.0 -> creates 1 alert for KA 01 AB 1042, NORMAL for KA 99 ZZ 4321
    r1 = pipeline.process_camera_tracks("CAM-01", frame, tracks, simulated_plates=sim_plates, now=100.0)
    assert r1[0]["alert_status"] == "STOLEN_ALERT"
    assert r1[0]["alert_id"] is not None
    assert r1[0]["alert_suppressed"] is False
    assert r1[1]["alert_status"] == "NORMAL"
    assert len(db.get_alerts()) == 1

    # Second check at t=110.0 (within 30s cooldown) -> duplicate alert row prevented
    r2 = pipeline.process_camera_tracks("CAM-01", frame, tracks, simulated_plates=sim_plates, now=110.0)
    assert r2[0]["alert_status"] == "STOLEN_ALERT"
    assert r2[0]["alert_suppressed"] is True
    assert len(db.get_alerts()) == 1

    # Third check at t=135.0 (after 30s cooldown) -> new alert row allowed
    r3 = pipeline.process_camera_tracks("CAM-01", frame, tracks, simulated_plates=sim_plates, now=135.0)
    assert r3[0]["alert_status"] == "STOLEN_ALERT"
    assert r3[0]["alert_suppressed"] is False
    assert len(db.get_alerts()) == 2


def test_independent_three_camera_anpr_with_unreadable_tracks(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "multicam_anpr.db")
    sim = TrafficSimulator(seed=42)
    vision = MultiCameraVision()
    anpr = ANPRProcessor(enable_ocr=False, allow_synthetic_fallback=True)
    pipeline = ANPRPipeline(db_manager=db, anpr=anpr)

    for cam_id in ("CAM-01", "CAM-02", "CAM-03"):
        frame = sim.get_camera_frame(cam_id)
        vis_res = vision.process_camera_frame(cam_id, frame)
        # No simulated_plates passed -> plates are unreadable, must not crash
        anpr_res = pipeline.process_camera_tracks(cam_id, frame, vis_res["tracks"])
        assert len(anpr_res) == len(vis_res["tracks"])
        for item in anpr_res:
            assert item["camera_id"] == cam_id
            assert item["recognition_status"] == "UNREADABLE"
            assert item["alert_status"] == "UNREADABLE"
            assert item["sighting_recorded"] is False
            assert item["data_source"] == "SYNTHETIC_TEST_DATA"


def test_anpr_pipeline_records_cross_camera_sightings_with_cooldown(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "pipeline_sightings.db")

    # Fake EasyOCR reader for deterministic OCR vs fallback verification
    class _FakeReader:
        def readtext(self, img, allowlist=None):
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "KA 05 MJ 4821", 0.94)]

    ocr_anpr = ANPRProcessor(enable_ocr=True, allow_synthetic_fallback=True, reader=_FakeReader())
    ocr_pipeline = ANPRPipeline(
        db_manager=db,
        anpr=ocr_anpr,
        alert_cooldown_seconds=30.0,
        sighting_cooldown_seconds=15.0,
    )

    frame = np.full((450, 800, 3), 240, dtype=np.uint8)
    cam1_tracks = [{"track_id": "TRACK-0001", "bbox": (100, 150, 44, 22), "vehicle_type": "bike"}]

    # Sighting 1 on CAM-01 via EasyOCR
    r1 = ocr_pipeline.process_camera_tracks("CAM-01", frame, cam1_tracks, now=100.0)
    assert r1[0]["sighting_recorded"] is True
    assert r1[0]["recognition_method"] == "easyocr"
    assert r1[0]["confidence"] == 0.94

    # Repeated frame on CAM-01 within 15s cooldown -> suppressed
    r2 = ocr_pipeline.process_camera_tracks("CAM-01", frame, cam1_tracks, now=105.0)
    assert r2[0]["sighting_recorded"] is False
    assert r2[0]["sighting_suppressed"] is True

    # Sighting on CAM-02 within 15s of CAM-01 -> recorded (per-camera cooldown)
    cam2_tracks = [{"track_id": "TRACK-0042", "bbox": (220, 180, 44, 22), "vehicle_type": "bike"}]
    r3 = ocr_pipeline.process_camera_tracks("CAM-02", frame, cam2_tracks, now=105.0)
    assert r3[0]["sighting_recorded"] is True

    # Sighting on CAM-03 via synthetic fallback (separate pipeline with OCR disabled)
    fb_anpr = ANPRProcessor(enable_ocr=False, allow_synthetic_fallback=True)
    fb_pipeline = ANPRPipeline(
        db_manager=db,
        anpr=fb_anpr,
        sighting_cooldown_seconds=15.0,
    )
    cam3_tracks = [{"track_id": "TRACK-0099", "bbox": (300, 200, 44, 22), "vehicle_type": "bike"}]
    r4 = fb_pipeline.process_camera_tracks(
        "CAM-03",
        frame,
        cam3_tracks,
        simulated_plates={"TRACK-0099": "ka-05-mj-4821"},
        now=106.0,
    )
    assert r4[0]["sighting_recorded"] is True
    assert r4[0]["recognition_method"] == "synthetic_fallback"
    assert r4[0]["confidence"] is None

    search = db.search_vehicle("KA05MJ4821")
    assert search["total_sightings"] == 3
    assert [s["camera_id"] for s in search["sightings"]] == ["CAM-01", "CAM-02", "CAM-03"]
    assert [s["track_id"] for s in search["sightings"]] == ["TRACK-0001", "TRACK-0042", "TRACK-0099"]
    assert [s["recognition_method"] for s in search["sightings"]] == [
        "easyocr",
        "easyocr",
        "synthetic_fallback",
    ]
    assert search["latest_camera_id"] == "CAM-03"
    assert search["permanent_vehicle_id"] is not None
    assert all(s["permanent_vehicle_id"] == search["permanent_vehicle_id"] for s in search["sightings"])
    assert all(s["vehicle_type"] == "bike" for s in search["sightings"])


def test_anpr_pipeline_ground_truth_prevents_heuristic_type_drift(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "gt_type_test.db")
    anpr = ANPRProcessor(enable_ocr=False, allow_synthetic_fallback=True)
    pipeline = ANPRPipeline(db_manager=db, anpr=anpr, sighting_cooldown_seconds=15.0)
    frame = np.zeros((450, 800, 3), dtype=np.uint8)

    # CAM-01: ground truth says 'car' even though vision detector guessed 'bike'
    r1 = pipeline.process_camera_tracks(
        "CAM-01",
        frame,
        [{"track_id": "TRACK-0010", "bbox": (50, 150, 44, 22), "vehicle_type": "bike"}],
        simulated_plates={"TRACK-0010": "KA 77 TT 1234"},
        ground_truth_types={"KA 77 TT 1234": "car"},
        now=10.0,
    )
    # CAM-02: no ground truth passed, vision detector guessed 'truck'
    r2 = pipeline.process_camera_tracks(
        "CAM-02",
        frame,
        [{"track_id": "TRACK-0022", "bbox": (150, 150, 112, 42), "vehicle_type": "truck"}],
        simulated_plates={"TRACK-0022": "KA 77 TT 1234"},
        now=12.0,
    )

    assert r1[0]["permanent_vehicle_id"] == r2[0]["permanent_vehicle_id"]
    assert r1[0]["vehicle_type"] == "car"
    assert r2[0]["vehicle_type"] == "car"

    search = db.search_vehicle("KA 77 TT 1234")
    assert search["vehicle_type"] == "car"
    assert [s["track_id"] for s in search["sightings"]] == ["TRACK-0010", "TRACK-0022"]
    assert all(s["vehicle_type"] == "car" for s in search["sightings"])


def test_lazy_ocr_initialization_and_empty_crop_skips_reader(monkeypatch):
    import vision.anpr as anpr_mod

    reader_inits = 0

    class _FakeReader:
        def readtext(self, img, allowlist=None):
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "KA 01 AB 1042", 0.91)]

    class _FakeEasyOCRModule:
        @staticmethod
        def Reader(langs, gpu=False, verbose=False):
            nonlocal reader_inits
            reader_inits += 1
            return _FakeReader()

    monkeypatch.setattr(anpr_mod, "_load_easyocr", lambda: _FakeEasyOCRModule)
    monkeypatch.setattr(anpr_mod, "_has_easyocr_package", lambda: True)

    anpr = ANPRProcessor(enable_ocr=True, allow_synthetic_fallback=True)
    # Instantiation and capability checks must not initialize the OCR reader.
    assert anpr.ocr_available is True
    assert anpr.ocr_initialized is False
    assert reader_inits == 0

    # Empty crop falls back without initializing EasyOCR.
    empty_res = anpr.recognize_plate(np.zeros((0, 0, 3), dtype=np.uint8), simulated_plate="KA 01 AB 1042")
    assert empty_res["status"] == "SIMULATED_FALLBACK"
    assert anpr.ocr_initialized is False
    assert reader_inits == 0

    # Valid crop lazily initializes the reader once and reuses it.
    crop = np.full((32, 120, 3), 240, dtype=np.uint8)
    res1 = anpr.recognize_plate(crop)
    res2 = anpr.recognize_plate(crop)
    assert res1["status"] == "RECOGNIZED"
    assert res2["status"] == "RECOGNIZED"
    assert anpr.ocr_initialized is True
    assert reader_inits == 1


def test_thread_safe_single_ocr_initialization(monkeypatch):
    import threading
    import time

    import vision.anpr as anpr_mod

    init_lock = threading.Lock()
    reader_inits = 0

    class _FakeReader:
        def readtext(self, img, allowlist=None):
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "KA 09 ZZ 1111", 0.95)]

    class _SlowEasyOCRModule:
        @staticmethod
        def Reader(langs, gpu=False, verbose=False):
            nonlocal reader_inits
            time.sleep(0.05)
            with init_lock:
                reader_inits += 1
            return _FakeReader()

    monkeypatch.setattr(anpr_mod, "_load_easyocr", lambda: _SlowEasyOCRModule)

    anpr = ANPRProcessor(enable_ocr=True, allow_synthetic_fallback=True)
    crop = np.full((32, 120, 3), 240, dtype=np.uint8)
    barrier = threading.Barrier(8)
    results = []
    results_lock = threading.Lock()

    def _worker():
        barrier.wait()
        res = anpr.recognize_plate(crop)
        with results_lock:
            results.append(res)

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert len(results) == 8
    assert all(r["plate_number"] == "KA 09 ZZ 1111" for r in results)
    assert reader_inits == 1


def test_ocr_init_failure_falls_back_without_retrying(monkeypatch):
    import vision.anpr as anpr_mod

    reader_attempts = 0

    class _FailingEasyOCRModule:
        @staticmethod
        def Reader(langs, gpu=False, verbose=False):
            nonlocal reader_attempts
            reader_attempts += 1
            raise RuntimeError("Simulated model download failure")

    monkeypatch.setattr(anpr_mod, "_load_easyocr", lambda: _FailingEasyOCRModule)

    anpr = ANPRProcessor(enable_ocr=True, allow_synthetic_fallback=True)
    crop = np.full((32, 120, 3), 240, dtype=np.uint8)

    r1 = anpr.recognize_plate(crop, simulated_plate="KA 01 AB 1042")
    r2 = anpr.recognize_plate(crop, simulated_plate="KA 01 AB 1042")

    assert r1["status"] == "SIMULATED_FALLBACK"
    assert r1["recognition_method"] == "synthetic_fallback"
    assert r2["status"] == "SIMULATED_FALLBACK"
    assert anpr.ocr_available is False
    assert reader_attempts == 1
