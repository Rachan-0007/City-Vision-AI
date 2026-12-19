"""Flask backend and real-time analytics service for CityVision AI."""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import cv2
from flask import Flask, Response, jsonify, render_template, request

import config
from analytics.engine import TrafficAnalyticsEngine
from database.db_manager import DatabaseManager
from simulator.plate_generator import normalize_plate
from simulator.traffic_sim import TRAFFIC_CONDITIONS, TrafficSimulator
from vision.anpr import ANPRPipeline, ANPRProcessor
from vision.tracker import MultiCameraVision

_PLATE_INPUT_RE = re.compile(r"^[A-Za-z0-9\s\-_.]+$")
_LOGGER = logging.getLogger(__name__)


def _validate_plate_input(raw_plate: Any) -> tuple[Optional[str], Optional[str]]:
    """Validate and normalize a user-supplied registration plate query."""
    if not isinstance(raw_plate, str):
        return None, "Missing or invalid 'plate' parameter"
    trimmed = raw_plate.strip()
    if not trimmed:
        return None, "Parameter 'plate' must not be empty"
    if len(trimmed) > 32:
        return None, "Parameter 'plate' must be at most 32 characters"
    if not _PLATE_INPUT_RE.match(trimmed):
        return None, "Parameter 'plate' contains unsupported characters"
    normalized = normalize_plate(trimmed)
    alnum_count = sum(1 for ch in normalized if ch.isalnum())
    if alnum_count < 4:
        return None, "Parameter 'plate' must contain at least 4 alphanumeric characters"
    return normalized, None


def _match_fallback_plates_by_bbox(
    tracks: list[dict[str, Any]],
    sim_vehicles: list[dict[str, Any]],
    max_dist: float = 55.0,
) -> dict[str, str]:
    """Associate track IDs to simulator plates strictly for explicit ANPR fallback."""
    mapping: dict[str, str] = {}
    for trk in tracks:
        tcx, tcy = trk["centroid"]
        best_plate = None
        best_dist = max_dist
        for veh in sim_vehicles:
            vcx = veh["x"] + veh["width"] / 2.0
            vcy = veh["y"] + veh["height"] / 2.0
            dist = math.hypot(tcx - vcx, tcy - vcy)
            if dist <= best_dist:
                best_dist = dist
                best_plate = veh["plate_number"]
        if best_plate is not None:
            mapping[trk["track_id"]] = best_plate
    return mapping


class CityVisionService:
    """Coordinates simulation, vision tracking, analytics, and ANPR in background."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        seed: Optional[int] = None,
        enable_ocr: Optional[bool] = None,
        anpr_rescan_frames: int = 20,
        sighting_cooldown_seconds: Optional[float] = None,
        run_initial_step: bool = True,
    ) -> None:
        resolved_enable_ocr = config.is_ocr_enabled() if enable_ocr is None else bool(enable_ocr)
        self.db_manager = DatabaseManager(db_path=db_path)
        self.simulator = TrafficSimulator(seed=seed)
        self.vision = MultiCameraVision()
        self.analytics = TrafficAnalyticsEngine(history_limit=90)
        self.anpr_processor = ANPRProcessor(
            enable_ocr=resolved_enable_ocr,
            allow_synthetic_fallback=True,
        )
        self.anpr_pipeline = ANPRPipeline(
            db_manager=self.db_manager,
            anpr=self.anpr_processor,
            alert_cooldown_seconds=30.0,
            sighting_cooldown_seconds=sighting_cooldown_seconds,
        )

        self._anpr_rescan_frames = max(1, int(anpr_rescan_frames))
        self._tick_count = 0
        self._last_tick_timestamp: Optional[str] = None
        self._last_scanned_tick: dict[tuple[str, str], int] = {}
        self._latest_jpegs: dict[str, bytes] = {}
        self._latest_analytics: dict[str, dict[str, Any]] = {}
        self._recent_plates: deque[dict[str, Any]] = deque(maxlen=20)

        self._compute_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._worker_lock = threading.Lock()
        self._running = False
        self._should_run = False
        self._interval_seconds = 0.09
        self._thread: Optional[threading.Thread] = None
        self._worker_stop_event: Optional[threading.Event] = None

        # Only run initial tick eagerly when no background worker will run it (e.g., tests/serverless).
        if run_initial_step:
            self.step_once(run_anpr=False)

    def get_worker_diagnostics(self) -> dict[str, Any]:
        """Return thread-safe worker heartbeat metadata for health checks."""
        with self._state_lock:
            return {
                "tick_count": self._tick_count,
                "last_tick_timestamp": self._last_tick_timestamp,
            }

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return bool(self._running and thread is not None and thread.is_alive())

    def _has_initial_snapshot(self) -> bool:
        with self._state_lock:
            return bool(self._latest_analytics) and len(self._latest_jpegs) == len(config.CAMERAS)

    def _ensure_initial_tick(self) -> None:
        """Populate initial frame and analytics snapshot lazily if tick 0 hasn't completed yet."""
        if self._has_initial_snapshot():
            return
        with self._compute_lock:
            if not self._has_initial_snapshot():
                self.step_once(run_anpr=False)

    def _spawn_worker_thread(self) -> None:
        interval_seconds = self._interval_seconds
        worker_stop = threading.Event()
        self._worker_stop_event = worker_stop

        def _worker() -> None:
            current = threading.current_thread()
            while self._running and not worker_stop.is_set() and self._thread is current:
                try:
                    # Keep the very first tick fast (skip EasyOCR init) so frames/analytics appear immediately.
                    self.step_once(run_anpr=self._tick_count > 0)
                except Exception:
                    # Keep worker resilient if a transient frame issue occurs, while logging diagnostics.
                    _LOGGER.exception("CityVisionWorker tick failed")
                worker_stop.wait(interval_seconds)

        self._thread = threading.Thread(
            target=_worker,
            daemon=True,
            name="CityVisionWorker",
        )
        self._thread.start()

    def ensure_worker_alive(self) -> None:
        """Restart the background worker thread if a process fork dropped it."""
        if not self._should_run:
            return
        thread = self._thread
        if thread is not None and thread.is_alive():
            return
        with self._worker_lock:
            if not self._should_run:
                return
            thread = self._thread
            if thread is not None and thread.is_alive():
                return
            self._running = True
            self._spawn_worker_thread()

    def start(self, interval_seconds: float = 0.09) -> None:
        """Start the controlled background processing thread (idempotent)."""
        with self._worker_lock:
            self._interval_seconds = float(interval_seconds)
            self._should_run = True
            if self.is_running:
                return
            self._running = True
            self._spawn_worker_thread()

    def stop(self) -> None:
        """Stop the background processing thread safely."""
        with self._worker_lock:
            self._should_run = False
            self._running = False
            if self._worker_stop_event is not None:
                self._worker_stop_event.set()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)

    def step_once(self, run_anpr: bool = True, max_anpr_per_tick: int = 2) -> None:
        """Advance simulation and run vision, analytics, and ANPR once per camera."""
        self.simulator.update(steps=1)

        with self._compute_lock:
            self._tick_count += 1
            current_tick = self._tick_count
            anpr_budget = max_anpr_per_tick if run_anpr else 0

            new_jpegs: dict[str, bytes] = {}
            new_analytics: dict[str, dict[str, Any]] = {}
            new_plates: list[dict[str, Any]] = []

            for cam_id in config.CAMERAS:
                raw_frame = self.simulator.get_camera_frame(cam_id)
                vis_res = self.vision.process_camera_frame(cam_id, raw_frame)
                analytics_res = self.analytics.process(cam_id, raw_frame, vis_res)
                sim_state = self.simulator.get_camera_state(cam_id)

                tracks = vis_res["tracks"]
                if anpr_budget > 0:
                    candidates = [
                        trk
                        for trk in tracks
                        if (current_tick - self._last_scanned_tick.get((cam_id, trk["track_id"]), -999))
                        >= self._anpr_rescan_frames
                    ]
                    tracks_to_scan = candidates[:anpr_budget]
                    anpr_budget -= len(tracks_to_scan)
                else:
                    tracks_to_scan = []

                if tracks_to_scan:
                    fallback_map = _match_fallback_plates_by_bbox(
                        tracks_to_scan,
                        sim_state["vehicles"],
                    )
                    ground_truth_types = {
                        normalize_plate(veh["plate_number"]): veh["vehicle_type"]
                        for veh in sim_state["vehicles"]
                    }
                    anpr_results = self.anpr_pipeline.process_camera_tracks(
                        cam_id,
                        raw_frame,
                        tracks_to_scan,
                        simulated_plates=fallback_map,
                        ground_truth_types=ground_truth_types,
                    )
                    for res in anpr_results:
                        key = (cam_id, res["track_id"])
                        self._last_scanned_tick[key] = current_tick
                        if res["plate_number"] is not None:
                            new_plates.append(res)

                annotated = vis_res["frame"]

                ok, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if ok:
                    new_jpegs[cam_id] = buffer.tobytes()

                analytics_res["sim_condition"] = sim_state["condition"]
                analytics_res["camera_name"] = sim_state["name"]
                analytics_res["location"] = sim_state["location"]
                analytics_res["active_alert_count"] = 0
                analytics_res["active_alert_plates"] = []
                new_analytics[cam_id] = analytics_res

            with self._state_lock:
                self._latest_jpegs.update(new_jpegs)
                self._latest_analytics.update(new_analytics)
                first_cam_snap = next(iter(new_analytics.values()), None)
                if first_cam_snap is not None:
                    self._last_tick_timestamp = first_cam_snap.get("timestamp")
                for plate_item in new_plates:
                    self._recent_plates.appendleft(plate_item)

    def get_frame_jpeg(self, camera_id: str) -> Optional[bytes]:
        """Return latest encoded JPEG frame bytes for *camera_id*."""
        self._ensure_initial_tick()
        with self._state_lock:
            return self._latest_jpegs.get(camera_id)

    def get_analytics_summary(self) -> dict[str, Any]:
        """Return aggregated and per-camera live analytics."""
        self._ensure_initial_tick()
        with self._state_lock:
            cameras_data: dict[str, dict[str, Any]] = {}
            total_current = 0
            total_cumulative = 0
            combined_dist = {cat: 0 for cat in config.VEHICLE_CATEGORIES}

            for cam_id in config.CAMERAS:
                snap = dict(self._latest_analytics.get(cam_id, {}))
                cameras_data[cam_id] = snap
                total_current += int(snap.get("current_vehicle_count", 0))
                total_cumulative += int(snap.get("cumulative_unique_count", 0))
                for cat, count in snap.get("vehicle_distribution", {}).items():
                    combined_dist[cat] = combined_dist.get(cat, 0) + int(count)

            return {
                "total_current_vehicles": total_current,
                "total_cumulative_vehicles": total_cumulative,
                "combined_distribution": combined_dist,
                "cameras": cameras_data,
                "ocr_enabled": self.anpr_processor.ocr_available,
                "data_source": "SYNTHETIC_SIMULATION",
            }

    def get_history(self, camera_id: Optional[str] = None, limit: int = 30) -> dict[str, Any]:
        """Return timestamped density score history for charts."""
        self._ensure_initial_tick()
        with self._state_lock:
            if camera_id is not None:
                return {camera_id: self.analytics.get_history(camera_id, limit=limit)}
            return {
                cam_id: self.analytics.get_history(cam_id, limit=limit)
                for cam_id in config.CAMERAS
            }

    def get_alerts_payload(
        self,
        limit: int = 25,
        camera_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return synthetic stolen-vehicle alerts and recent plate reads."""
        alerts = self.db_manager.get_alerts(limit=limit, camera_id=camera_id)
        with self._state_lock:
            recent_plates = list(self._recent_plates)[:limit]
        return {
            "alerts": alerts,
            "recent_plates": recent_plates,
            "stolen_watchlist_count": len(self.db_manager.get_stolen_vehicles()),
            "data_source": "SYNTHETIC_TEST_DATA",
        }

    def set_condition(self, condition: str, camera_id: Optional[str] = None) -> dict[str, Any]:
        """Update simulation traffic condition for one or all cameras."""
        target = None if (camera_id is None or camera_id.upper() == "ALL") else camera_id
        self.simulator.set_traffic_condition(condition, camera_id=target)
        with self._state_lock:
            for cam_id, snap in self._latest_analytics.items():
                if target is None or cam_id == target:
                    snap["sim_condition"] = self.simulator.get_camera_state(cam_id)["condition"]
        return {
            "status": "updated",
            "condition": condition.strip().upper(),
            "camera_id": target or "ALL",
        }

    def search_vehicle(self, plate_number: str) -> dict[str, Any]:
        """Search persistent vehicle sightings and missing status for *plate_number*."""
        return self.db_manager.search_vehicle(plate_number)

    def get_vehicle_history(self, plate_number: str) -> dict[str, Any]:
        """Return complete chronological movement history for *plate_number*."""
        result = self.db_manager.search_vehicle(plate_number)
        return {
            "permanent_vehicle_id": result["permanent_vehicle_id"],
            "plate_number": result["plate_number"],
            "found": result["found"],
            "vehicle_type": result["vehicle_type"],
            "vehicle_type_source": result["vehicle_type_source"],
            "total_sightings": result["total_sightings"],
            "first_sighting": result["first_sighting"],
            "latest_sighting": result["latest_sighting"],
            "latest_camera_id": result["latest_camera_id"],
            "latest_camera_location": result["latest_camera_location"],
            "location_disclaimer": result["location_disclaimer"],
            "reported_missing": result["reported_missing"],
            "missing_report": result["missing_report"],
            "sightings": result["sightings"],
            "data_source": "SYNTHETIC_TEST_DATA",
        }

    def report_missing_vehicle(
        self,
        plate_number: str,
        vehicle_type: Optional[str] = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Mark a synthetic test vehicle as reported missing and include historical summary."""
        report = self.db_manager.report_missing_vehicle(
            plate_number=plate_number,
            vehicle_type=vehicle_type,
            notes=notes,
        )
        search_summary = self.db_manager.search_vehicle(report["plate_number"])
        return {
            "status": "reported_missing",
            "permanent_vehicle_id": search_summary["permanent_vehicle_id"],
            "plate_number": report["plate_number"],
            "reported_missing": True,
            "missing_report": report,
            "vehicle_type": search_summary["vehicle_type"],
            "vehicle_type_source": search_summary["vehicle_type_source"],
            "total_sightings": search_summary["total_sightings"],
            "first_sighting": search_summary["first_sighting"],
            "latest_sighting": search_summary["latest_sighting"],
            "latest_camera_id": search_summary["latest_camera_id"],
            "latest_camera_location": search_summary["latest_camera_location"],
            "location_disclaimer": search_summary["location_disclaimer"],
            "sightings": search_summary["sightings"],
            "data_source": "SYNTHETIC_TEST_DATA",
        }

    def get_missing_vehicles(self) -> list[dict[str, Any]]:
        """Return all reported missing synthetic vehicles."""
        return self.db_manager.get_missing_vehicles()


def create_app(
    db_path: Optional[Path | str] = None,
    start_worker: bool = True,
    enable_ocr: Optional[bool] = None,
    seed: Optional[int] = None,
) -> Flask:
    """Create and configure the CityVision AI Flask application."""
    app = Flask(__name__)
    resolved_enable_ocr = config.is_ocr_enabled() if enable_ocr is None else bool(enable_ocr)

    service = CityVisionService(
        db_path=db_path,
        seed=seed,
        enable_ocr=resolved_enable_ocr,
        run_initial_step=not start_worker,
    )
    app.extensions["cityvision"] = service

    if start_worker:
        service.start()

    @app.before_request
    def _handle_preflight_and_worker() -> Optional[Response]:
        service.ensure_worker_alive()
        if request.method == "OPTIONS":
            return app.make_response(("", 204))
        return None

    @app.after_request
    def _add_cors_headers(response: Response) -> Response:
        origin = (request.headers.get("Origin") or "").strip().rstrip("/")
        if origin in config.CORS_ALLOWED_ORIGINS:
            allow_origin = origin
        elif not origin:
            allow_origin = config.VERCEL_PRODUCTION_ORIGIN
        else:
            allow_origin = ""

        if allow_origin:
            response.headers["Access-Control-Allow-Origin"] = allow_origin
        response.headers.add("Vary", "Origin")
        response.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        response.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Accept")
        response.headers.setdefault("Access-Control-Max-Age", "600")
        return response

    @app.route("/")
    def dashboard() -> str:
        return render_template(
            "dashboard.html",
            cameras=config.CAMERAS,
            conditions=TRAFFIC_CONDITIONS,
        )

    @app.route("/api/health")
    def health() -> Response:
        diag = service.get_worker_diagnostics()
        return jsonify(
            {
                "status": "ok",
                "worker_running": service.is_running,
                "tick_count": diag["tick_count"],
                "last_tick_timestamp": diag["last_tick_timestamp"],
                "cameras": list(config.CAMERAS.keys()),
                "data_source": "SYNTHETIC_SIMULATION",
            }
        )

    @app.route("/api/frame/<camera_id>")
    def camera_frame_snapshot(camera_id: str) -> Any:
        if camera_id not in config.CAMERAS:
            return jsonify({"error": f"Unknown camera '{camera_id}'"}), 404
        jpeg = service.get_frame_jpeg(camera_id)
        if jpeg is None:
            return jsonify({"error": "Frame not available yet"}), 503
        resp = Response(jpeg, mimetype="image/jpeg")
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
        return resp

    @app.route("/video_feed/<camera_id>")
    def video_feed(camera_id: str) -> Any:
        if camera_id not in config.CAMERAS:
            return jsonify({"error": f"Unknown camera '{camera_id}'"}), 404

        def _generate():
            try:
                while True:
                    jpeg = service.get_frame_jpeg(camera_id)
                    if jpeg is not None:
                        yield (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                        )
                    time.sleep(0.09)
            except GeneratorExit:
                return

        resp = Response(
            _generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        resp.headers["Pragma"] = "no-cache"
        resp.headers["X-Accel-Buffering"] = "no"
        resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
        return resp

    @app.route("/api/analytics")
    def api_analytics() -> Response:
        return jsonify(service.get_analytics_summary())

    @app.route("/api/distribution")
    def api_distribution() -> Response:
        summary = service.get_analytics_summary()
        return jsonify(
            {
                "combined_distribution": summary["combined_distribution"],
                "cameras": {
                    cid: data.get("vehicle_distribution", {})
                    for cid, data in summary["cameras"].items()
                },
            }
        )

    @app.route("/api/congestion")
    def api_congestion() -> Response:
        summary = service.get_analytics_summary()
        return jsonify(
            {
                cid: {
                    "congestion_category": data.get("congestion_category", "LOW"),
                    "density_score": data.get("density_score", 0.0),
                    "road_occupancy_pct": data.get("road_occupancy_pct", 0.0),
                    "sim_condition": data.get("sim_condition", "MODERATE"),
                }
                for cid, data in summary["cameras"].items()
            }
        )

    @app.route("/api/history")
    def api_history() -> Any:
        camera_id = request.args.get("camera_id")
        if camera_id is not None and camera_id not in config.CAMERAS:
            return jsonify({"error": f"Unknown camera '{camera_id}'"}), 404
        try:
            limit = int(request.args.get("limit", 30))
        except ValueError:
            return jsonify({"error": "Invalid limit parameter"}), 400
        return jsonify(service.get_history(camera_id=camera_id, limit=limit))

    @app.route("/api/alerts")
    def api_alerts() -> Any:
        camera_id = request.args.get("camera_id")
        if camera_id is not None and camera_id not in config.CAMERAS:
            return jsonify({"error": f"Unknown camera '{camera_id}'"}), 404
        try:
            limit = int(request.args.get("limit", 25))
        except ValueError:
            return jsonify({"error": "Invalid limit parameter"}), 400
        return jsonify(service.get_alerts_payload(limit=limit, camera_id=camera_id))

    @app.route("/api/condition", methods=["POST"])
    def api_condition() -> Any:
        payload = request.get_json(silent=True) or {}
        condition = payload.get("condition")
        camera_id = payload.get("camera_id")
        if not condition or not isinstance(condition, str):
            return jsonify({"error": "Missing 'condition' field"}), 400
        try:
            res = service.set_condition(condition=condition, camera_id=camera_id)
            return jsonify(res)
        except KeyError as exc:
            return jsonify({"error": str(exc)}), 404
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/vehicle/search")
    def api_vehicle_search() -> Any:
        raw_plate = request.args.get("plate")
        normalized, err = _validate_plate_input(raw_plate)
        if err is not None or normalized is None:
            return jsonify({"error": err or "Invalid plate parameter"}), 400
        return jsonify(service.search_vehicle(normalized))

    @app.route("/api/vehicle/history")
    def api_vehicle_history() -> Any:
        raw_plate = request.args.get("plate")
        normalized, err = _validate_plate_input(raw_plate)
        if err is not None or normalized is None:
            return jsonify({"error": err or "Invalid plate parameter"}), 400
        return jsonify(service.get_vehicle_history(normalized))

    @app.route("/api/vehicle/report-missing", methods=["POST"])
    def api_vehicle_report_missing() -> Any:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Invalid JSON request body"}), 400

        raw_plate = payload.get("plate") if "plate" in payload else payload.get("plate_number")
        normalized, err = _validate_plate_input(raw_plate)
        if err is not None or normalized is None:
            return jsonify({"error": err or "Invalid plate parameter"}), 400

        vehicle_type = payload.get("vehicle_type")
        if vehicle_type is not None:
            if not isinstance(vehicle_type, str) or len(vehicle_type.strip()) > 32:
                return jsonify({"error": "Invalid 'vehicle_type' field"}), 400
            vt_clean = vehicle_type.strip().lower()
            if vt_clean and not re.match(r"^[a-z0-9_]+$", vt_clean):
                return jsonify({"error": "Invalid 'vehicle_type' format"}), 400
            vehicle_type = vt_clean or None

        notes = payload.get("notes", "")
        if notes is None:
            notes = ""
        if not isinstance(notes, str) or len(notes) > 250:
            return jsonify({"error": "Invalid 'notes' field (max 250 chars)"}), 400

        return jsonify(
            service.report_missing_vehicle(
                plate_number=normalized,
                vehicle_type=vehicle_type,
                notes=notes,
            )
        )

    @app.route("/api/vehicle/missing")
    def api_vehicle_missing_list() -> Any:
        return jsonify(
            {
                "missing_vehicles": service.get_missing_vehicles(),
                "data_source": "SYNTHETIC_TEST_DATA",
            }
        )

    return app


_default_app: Optional[Flask] = None
_default_app_lock = threading.Lock()


def __getattr__(name: str) -> Any:
    """Lazily expose a single `app` instance for `app:app` / Vercel without duplicating `app:create_app()`."""
    if name == "app":
        global _default_app
        if _default_app is None:
            with _default_app_lock:
                if _default_app is None:
                    _default_app = create_app(
                        start_worker=not config.is_vercel_env(),
                        enable_ocr=config.is_ocr_enabled(),
                    )
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    debug_mode = False
    port = int(os.environ.get("PORT", "5000"))
    default_host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    host = os.environ.get("HOST", default_host)
    __getattr__("app").run(host=host, port=port, debug=debug_mode, threaded=True)
