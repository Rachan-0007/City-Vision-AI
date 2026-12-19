"""Integration tests for the Flask backend and CityVision AI dashboard."""

import pytest

import config
from app import create_app


@pytest.fixture()
def client(tmp_path):
    app = create_app(
        db_path=tmp_path / "test_app.db",
        start_worker=False,
        enable_ocr=False,
        seed=42,
    )
    app.config["TESTING"] = True
    service = app.extensions["cityvision"]
    # Advance a couple of ticks so history has multiple points.
    service.step_once()
    service.step_once()
    with app.test_client() as test_client:
        yield test_client
    service.stop()


def test_dashboard_page_loads(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "CityVision AI" in html
    assert "SYNTHETIC SIMULATION" in html
    for cam_id in config.CAMERAS:
        assert cam_id in html
    assert "chart.js" in html.lower()


def test_health_and_camera_frame_endpoints(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    for cam_id in config.CAMERAS:
        frame_resp = client.get(f"/api/frame/{cam_id}")
        assert frame_resp.status_code == 200
        assert frame_resp.mimetype == "image/jpeg"
        assert frame_resp.data.startswith(b"\xff\xd8")


def test_analytics_distribution_congestion_and_history_apis(client):
    analytics = client.get("/api/analytics")
    assert analytics.status_code == 200
    data = analytics.get_json()
    assert set(data["cameras"].keys()) == set(config.CAMERAS.keys())
    assert data["total_current_vehicles"] >= 0
    assert data["total_cumulative_vehicles"] >= data["total_current_vehicles"]

    dist = client.get("/api/distribution")
    assert dist.status_code == 200
    assert set(dist.get_json()["combined_distribution"].keys()) == set(config.VEHICLE_CATEGORIES)

    cong = client.get("/api/congestion")
    assert cong.status_code == 200
    cong_data = cong.get_json()
    assert set(cong_data.keys()) == set(config.CAMERAS.keys())
    for cam_id in config.CAMERAS:
        assert cong_data[cam_id]["congestion_category"] in ("LOW", "MODERATE", "HEAVY")

    hist = client.get("/api/history?limit=10")
    assert hist.status_code == 200
    hist_data = hist.get_json()
    assert set(hist_data.keys()) == set(config.CAMERAS.keys())
    assert len(hist_data["CAM-01"]) >= 3


def test_condition_control_updates_simulation(client):
    resp = client.post(
        "/api/condition",
        json={"camera_id": "CAM-01", "condition": "HEAVY"},
    )
    assert resp.status_code == 200
    assert resp.get_json()["condition"] == "HEAVY"

    analytics = client.get("/api/analytics").get_json()
    assert analytics["cameras"]["CAM-01"]["sim_condition"] == "HEAVY"

    resp_all = client.post(
        "/api/condition",
        json={"camera_id": "ALL", "condition": "LOW"},
    )
    assert resp_all.status_code == 200
    analytics_after = client.get("/api/analytics").get_json()
    for cam_id in config.CAMERAS:
        assert analytics_after["cameras"][cam_id]["sim_condition"] == "LOW"

    bad_cond = client.post("/api/condition", json={"camera_id": "CAM-01", "condition": "INVALID"})
    assert bad_cond.status_code == 400


def test_alerts_endpoint_and_stolen_alert_recording(client):
    # Trigger a synthetic stolen plate check directly on the service's DB to verify alert retrieval
    service = client.application.extensions["cityvision"]
    service.db_manager.check_plate("KA 01 AB 1042", "CAM-02")

    resp = client.get("/api/alerts?limit=10")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["data_source"] == "SYNTHETIC_TEST_DATA"
    assert payload["stolen_watchlist_count"] >= 10
    assert any(a["plate_number"] == "KA 01 AB 1042" for a in payload["alerts"])


def test_missing_camera_ids_handled_safely(client):
    assert client.get("/api/frame/CAM-99").status_code == 404
    assert client.get("/video_feed/CAM-99").status_code == 404
    assert client.get("/api/history?camera_id=CAM-99").status_code == 404
    assert client.get("/api/alerts?camera_id=CAM-99").status_code == 404
    assert (
        client.post("/api/condition", json={"camera_id": "CAM-99", "condition": "LOW"}).status_code
        == 404
    )


def test_dashboard_includes_vehicle_search_section(client):
    html = client.get("/").get_data(as_text=True)
    assert "Vehicle Search &amp; Movement History" in html or "Vehicle Search & Movement History" in html
    assert "vehicle-search-form" in html
    assert "vehicle-history-body" in html
    assert "report-missing-btn" in html
    assert "vs-sum-perm-id" in html
    assert "vs-latest-perm-id" in html


def test_stolen_vehicle_count_and_camera_alerts_hidden(client):
    html = client.get("/").get_data(as_text=True)
    assert "kpi-alert-count" not in html
    assert "kpi-watchlist-count" not in html
    assert "nav-alert-pill" not in html
    assert "alerts-visible-count" not in html
    for cam_id in config.CAMERAS:
        assert f"cam-alert-{cam_id}" not in html

    service = client.application.extensions["cityvision"]
    service.step_once(run_anpr=True, max_anpr_per_tick=10)
    stolen_plates = {row["plate_number"] for row in service.db_manager.get_stolen_vehicles()}
    for cam_id in config.CAMERAS:
        sim_plates = {v["plate_number"] for v in service.simulator.get_camera_vehicles(cam_id)}
        assert sim_plates.isdisjoint(stolen_plates)

    analytics = client.get("/api/analytics").get_json()
    for cam_id in config.CAMERAS:
        assert analytics["cameras"][cam_id]["active_alert_count"] == 0
        assert analytics["cameras"][cam_id]["active_alert_plates"] == []


def test_vehicle_search_history_and_missing_endpoints(client, tmp_path):
    service = client.application.extensions["cityvision"]
    db = service.db_manager

    # Seed sightings for a vehicle across CAM-01 -> CAM-02 -> CAM-03
    db.record_sighting(
        plate_number="KA 01 AB 1042",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.92,
        timestamp="2026-12-09T11:00:00+00:00",
    )
    db.record_sighting(
        plate_number="KA 01 AB 1042",
        camera_id="CAM-02",
        track_id="TRACK-0005",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        ocr_confidence=None,
        timestamp="2026-12-09T11:04:00+00:00",
    )
    db.record_sighting(
        plate_number="KA 01 AB 1042",
        camera_id="CAM-03",
        track_id="TRACK-0011",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.89,
        timestamp="2026-12-09T11:09:00+00:00",
    )

    # Search with unnormalized query
    search_resp = client.get("/api/vehicle/search?plate=ka-01-ab1042")
    assert search_resp.status_code == 200
    search_data = search_resp.get_json()
    assert search_data["found"] is True
    assert search_data["permanent_vehicle_id"].startswith("PVEH-")
    assert search_data["plate_number"] == "KA 01 AB 1042"
    assert search_data["vehicle_type"] == "car"
    assert search_data["total_sightings"] == 3
    assert search_data["first_sighting"]["camera_id"] == "CAM-01"
    assert search_data["latest_sighting"]["camera_id"] == "CAM-03"
    assert search_data["latest_camera_id"] == "CAM-03"
    assert "Indiranagar" in search_data["latest_camera_location"]
    assert "not the vehicle's current location" in search_data["location_disclaimer"].lower()
    assert all(
        s["permanent_vehicle_id"] == search_data["permanent_vehicle_id"]
        for s in search_data["sightings"]
    )
    assert [s["track_id"] for s in search_data["sightings"]] == [
        "TRACK-0001",
        "TRACK-0005",
        "TRACK-0011",
    ]

    # History endpoint returns chronological list
    hist_resp = client.get("/api/vehicle/history?plate=ka01ab1042")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.get_json()
    assert hist_data["permanent_vehicle_id"] == search_data["permanent_vehicle_id"]
    assert [s["camera_id"] for s in hist_data["sightings"]] == ["CAM-01", "CAM-02", "CAM-03"]

    # Unknown registration number
    unknown_resp = client.get("/api/vehicle/search?plate=TN01ZZ9999")
    assert unknown_resp.status_code == 200
    unknown_data = unknown_resp.get_json()
    assert unknown_data["found"] is False
    assert unknown_data["plate_number"] == "TN 01 ZZ 9999"
    assert unknown_data["total_sightings"] == 0
    assert unknown_data["sightings"] == []

    # Report missing synthetic vehicle
    missing_resp = client.post(
        "/api/vehicle/report-missing",
        json={"plate": "ka 01 ab 1042", "notes": "Synthetic test missing report"},
    )
    assert missing_resp.status_code == 200
    missing_data = missing_resp.get_json()
    assert missing_data["reported_missing"] is True
    assert missing_data["plate_number"] == "KA 01 AB 1042"
    assert missing_data["total_sightings"] == 3
    assert missing_data["latest_camera_id"] == "CAM-03"
    assert "not the vehicle's current location" in missing_data["location_disclaimer"].lower()

    # Verify search reflects reported_missing
    after_missing = client.get("/api/vehicle/search?plate=KA01AB1042").get_json()
    assert after_missing["reported_missing"] is True
    assert after_missing["missing_report"]["status"] == "MISSING"

    # Input validation
    assert client.get("/api/vehicle/search").status_code == 400
    assert client.get("/api/vehicle/search?plate=").status_code == 400
    assert client.get("/api/vehicle/search?plate=KA;DROP TABLE").status_code == 400
    assert client.get("/api/vehicle/history?plate=ab").status_code == 400
    assert client.post("/api/vehicle/report-missing", json={}).status_code == 400
    assert client.post("/api/vehicle/report-missing", json={"plate": "'; DROP TABLE--"}).status_code == 400


def test_vehicle_sightings_persist_across_app_restart(tmp_path):
    db_file = tmp_path / "restart_persist.db"

    app1 = create_app(db_path=db_file, start_worker=False, enable_ocr=False, seed=7)
    svc1 = app1.extensions["cityvision"]
    svc1.step_once(run_anpr=True, max_anpr_per_tick=10)
    recent = svc1.get_alerts_payload(limit=20)["recent_plates"]
    recorded_plates = [p["plate_number"] for p in recent if p.get("plate_number")]
    assert len(recorded_plates) > 0
    target_plate = recorded_plates[0]
    svc1.stop()

    # Create a new app pointing to the same SQLite database
    app2 = create_app(db_path=db_file, start_worker=False, enable_ocr=False, seed=99)
    with app2.test_client() as client2:
        resp = client2.get(f"/api/vehicle/search?plate={target_plate}")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["found"] is True
        assert data["total_sightings"] >= 1
    app2.extensions["cityvision"].stop()


def test_cors_allows_exact_vercel_production_origin_and_preflight(client):
    vercel_origin = "https://city-vision-ai-two.vercel.app"

    health = client.get("/api/health", headers={"Origin": vercel_origin})
    assert health.status_code == 200
    assert health.headers.get("Access-Control-Allow-Origin") == vercel_origin
    assert "Origin" in (health.headers.get("Vary") or "")

    for endpoint in ("/api/condition", "/api/vehicle/report-missing"):
        preflight = client.open(
            endpoint,
            method="OPTIONS",
            headers={
                "Origin": vercel_origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
        assert preflight.status_code == 204
        assert preflight.headers.get("Access-Control-Allow-Origin") == vercel_origin
        assert "POST" in (preflight.headers.get("Access-Control-Allow-Methods") or "")
        assert "Content-Type" in (preflight.headers.get("Access-Control-Allow-Headers") or "")

    disallowed = client.get("/api/health", headers={"Origin": "https://untrusted.example.com"})
    assert disallowed.status_code == 200
    assert disallowed.headers.get("Access-Control-Allow-Origin") is None


def test_video_feed_and_frame_cross_origin_headers(client):
    frame_resp = client.get("/api/frame/CAM-01")
    assert frame_resp.status_code == 200
    assert frame_resp.headers.get("Cross-Origin-Resource-Policy") == "cross-origin"
    assert "no-store" in (frame_resp.headers.get("Cache-Control") or "")

    stream_resp = client.get("/video_feed/CAM-01")
    try:
        assert stream_resp.status_code == 200
        assert "multipart/x-mixed-replace" in stream_resp.mimetype
        assert stream_resp.headers.get("Cross-Origin-Resource-Policy") == "cross-origin"
        assert stream_resp.headers.get("X-Accel-Buffering") == "no"
        assert "no-store" in (stream_resp.headers.get("Cache-Control") or "")
        first_chunk = next(stream_resp.response)
        assert b"Content-Type: image/jpeg" in first_chunk
    finally:
        stream_resp.close()


def test_worker_auto_heals_if_thread_dropped_after_fork(tmp_path):
    app = create_app(
        db_path=tmp_path / "fork_heal.db",
        start_worker=False,
        enable_ocr=False,
        seed=42,
    )
    service = app.extensions["cityvision"]
    # Simulate forked child process where _should_run was True but thread was not copied.
    service._should_run = True
    service._running = True
    service._thread = None

    try:
        with app.test_client() as test_client:
            resp = test_client.get("/api/health")
            assert resp.status_code == 200
            assert resp.get_json()["worker_running"] is True
    finally:
        service.stop()


def test_create_app_returns_flask_quickly_and_module_import_is_lazy(tmp_path):
    import importlib
    import sys

    from flask import Flask

    # Fresh import should not eagerly build a second Flask app when using app:create_app()
    sys.modules.pop("app", None)
    app_mod = importlib.import_module("app")
    assert app_mod._default_app is None

    flask_app = app_mod.create_app(
        db_path=tmp_path / "factory_test.db",
        start_worker=True,
        enable_ocr=False,
        seed=42,
    )
    assert isinstance(flask_app, Flask)
    svc = flask_app.extensions["cityvision"]
    try:
        with flask_app.test_client() as c:
            health = c.get("/api/health")
            assert health.status_code == 200
            assert health.get_json()["worker_running"] is True
            analytics = c.get("/api/analytics")
            assert analytics.status_code == 200
            assert set(analytics.get_json()["cameras"].keys()) == set(config.CAMERAS.keys())
    finally:
        svc.stop()


def test_render_env_disables_ocr_while_preserving_local_and_override(monkeypatch, tmp_path):
    for key in ("RENDER", "RENDER_SERVICE_ID", "RENDER_EXTERNAL_URL", "VERCEL", "VERCEL_ENV", "CITYVISION_ENABLE_OCR"):
        monkeypatch.delenv(key, raising=False)
    assert config.is_render_env() is False
    assert config.is_ocr_enabled() is True

    monkeypatch.setenv("RENDER", "true")
    assert config.is_render_env() is True
    assert config.is_ocr_enabled() is False

    app = create_app(db_path=tmp_path / "render_env.db", start_worker=True, seed=42)
    svc = app.extensions["cityvision"]
    try:
        assert svc.anpr_processor.enable_ocr is False
        assert svc.anpr_processor.ocr_initialized is False
        svc.step_once(run_anpr=True, max_anpr_per_tick=4)
        assert svc.anpr_processor.ocr_initialized is False

        with app.test_client() as c:
            assert c.get("/api/health").status_code == 200
            assert c.get("/api/alerts").status_code == 200
            assert c.get("/api/history").status_code == 200
            analytics = c.get("/api/analytics")
            assert analytics.status_code == 200
            assert analytics.get_json()["ocr_enabled"] is False
            frame = c.get("/api/frame/CAM-01")
            assert frame.status_code == 200
            assert frame.data.startswith(b"\xff\xd8")
    finally:
        svc.stop()

    monkeypatch.setenv("CITYVISION_ENABLE_OCR", "true")
    assert config.is_ocr_enabled() is True

    monkeypatch.delenv("RENDER", raising=False)
    monkeypatch.setenv("CITYVISION_ENABLE_OCR", "false")
    assert config.is_ocr_enabled() is False


def test_api_startup_skips_eager_ocr_and_single_worker_under_concurrency(monkeypatch, tmp_path):
    import threading
    import vision.anpr as anpr_mod

    load_calls = 0

    def _tracking_load():
        nonlocal load_calls
        load_calls += 1
        return None

    monkeypatch.setattr(anpr_mod, "_load_easyocr", _tracking_load)
    monkeypatch.setattr(anpr_mod, "_has_easyocr_package", lambda: True)

    app = create_app(
        db_path=tmp_path / "lazy_startup.db",
        start_worker=False,
        enable_ocr=True,
        seed=42,
    )
    svc = app.extensions["cityvision"]
    try:
        assert load_calls == 0
        assert svc.anpr_processor.ocr_initialized is False

        with app.test_client() as c:
            assert c.get("/api/health").status_code == 200
            assert c.get("/api/alerts").status_code == 200
            assert c.get("/api/history").status_code == 200
            analytics = c.get("/api/analytics")
            assert analytics.status_code == 200
            assert analytics.get_json()["ocr_enabled"] is True
            assert c.get("/api/frame/CAM-01").status_code == 200

        # Core startup & read endpoints must not trigger EasyOCR model loading.
        assert load_calls == 0
        assert svc.anpr_processor.ocr_initialized is False

        # Concurrent ensure_worker_alive() calls must spawn only one background worker thread.
        svc._should_run = True
        svc._running = True
        svc._thread = None
        barrier = threading.Barrier(6)

        def _heal():
            barrier.wait()
            svc.ensure_worker_alive()

        threads = [threading.Thread(target=_heal) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        worker_threads = [t for t in threading.enumerate() if t.name == "CityVisionWorker" and t.is_alive()]
        assert len(worker_threads) == 1
    finally:
        svc.stop()


def test_worker_lifecycle_concurrent_is_running_ensure_and_stop(tmp_path):
    import threading

    app = create_app(
        db_path=tmp_path / "lifecycle_race.db",
        start_worker=False,
        enable_ocr=False,
        seed=42,
    )
    svc = app.extensions["cityvision"]
    errors: list[Exception] = []
    stop_signal = threading.Event()

    def _reader_loop():
        try:
            while not stop_signal.is_set():
                _ = svc.is_running
                svc.ensure_worker_alive()
        except Exception as exc:  # pragma: no cover - regression guard
            errors.append(exc)

    def _toggler_loop():
        try:
            for _ in range(15):
                svc.start(interval_seconds=0.02)
                svc.stop()
        except Exception as exc:  # pragma: no cover - regression guard
            errors.append(exc)

    readers = [threading.Thread(target=_reader_loop) for _ in range(4)]
    togglers = [threading.Thread(target=_toggler_loop) for _ in range(2)]
    try:
        for t in readers + togglers:
            t.start()
        for t in togglers:
            t.join(timeout=10.0)
        stop_signal.set()
        for t in readers:
            t.join(timeout=5.0)
        assert errors == []
        assert svc.is_running is False
    finally:
        stop_signal.set()
        svc.stop()
