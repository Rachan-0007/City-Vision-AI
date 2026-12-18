# CityVision_Ai — Full Project Source Code Bundle

Total files included: 29

## Table of Contents
- `analytics/__init__.py` (434 bytes)
- `analytics/congestion.py` (1363 bytes)
- `analytics/engine.py` (3442 bytes)
- `analytics/traffic_density.py` (3494 bytes)
- `analytics/vehicle_count.py` (1931 bytes)
- `app.py` (22144 bytes)
- `config.py` (2017 bytes)
- `database/__init__.py` (42 bytes)
- `database/db_manager.py` (38371 bytes)
- `requirements.txt` (77 bytes)
- `simulator/__init__.py` (44 bytes)
- `simulator/plate_generator.py` (3654 bytes)
- `simulator/traffic_sim.py` (22574 bytes)
- `simulator/vehicles.py` (3286 bytes)
- `static/css/style.css` (51569 bytes)
- `static/js/dashboard.js` (45341 bytes)
- `templates/dashboard.html` (45796 bytes)
- `tests/__init__.py` (52 bytes)
- `tests/test_analytics.py` (5126 bytes)
- `tests/test_anpr.py` (10124 bytes)
- `tests/test_app.py` (10933 bytes)
- `tests/test_database.py` (16301 bytes)
- `tests/test_plate_generator.py` (1485 bytes)
- `tests/test_traffic_sim.py` (4169 bytes)
- `tests/test_vision.py` (4042 bytes)
- `vision/__init__.py` (72 bytes)
- `vision/anpr.py` (12062 bytes)
- `vision/detector.py` (4760 bytes)
- `vision/tracker.py` (14959 bytes)

---
## `analytics/__init__.py`

```python
"""Traffic analytics package for counting, density, and congestion classification."""

from analytics.congestion import CongestionClassifier
from analytics.engine import TrafficAnalyticsEngine
from analytics.traffic_density import TrafficDensityCalculator
from analytics.vehicle_count import VehicleCounter

__all__ = [
    "CongestionClassifier",
    "TrafficAnalyticsEngine",
    "TrafficDensityCalculator",
    "VehicleCounter",
]
```

---
## `analytics/congestion.py`

```python
"""Congestion level classification based on configurable density thresholds."""

from __future__ import annotations

from typing import Any

import config


class CongestionClassifier:
    """Classifies traffic density scores into LOW, MODERATE, or HEAVY."""

    def __init__(
        self,
        low_max: float | None = None,
        moderate_max: float | None = None,
    ) -> None:
        self.low_max = (
            float(low_max)
            if low_max is not None
            else float(config.CONGESTION_SCORE_THRESHOLDS["LOW_MAX"])
        )
        self.moderate_max = (
            float(moderate_max)
            if moderate_max is not None
            else float(config.CONGESTION_SCORE_THRESHOLDS["MODERATE_MAX"])
        )
        if self.low_max >= self.moderate_max:
            raise ValueError("low_max must be strictly less than moderate_max.")

    def classify(self, density_score: float) -> dict[str, Any]:
        """Classify *density_score* into LOW, MODERATE, or HEAVY."""
        score = round(max(0.0, min(100.0, float(density_score))), 2)
        if score < self.low_max:
            category = "LOW"
        elif score <= self.moderate_max:
            category = "MODERATE"
        else:
            category = "HEAVY"

        return {
            "congestion_category": category,
            "density_score": score,
        }
```

---
## `analytics/engine.py`

```python
"""Integrated multi-camera traffic analytics engine with timestamped history."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

from analytics.congestion import CongestionClassifier
from analytics.traffic_density import TrafficDensityCalculator
from analytics.vehicle_count import VehicleCounter


class TrafficAnalyticsEngine:
    """Computes live traffic metrics, density, congestion, and history per camera."""

    def __init__(
        self,
        counter: Optional[VehicleCounter] = None,
        density_calculator: Optional[TrafficDensityCalculator] = None,
        classifier: Optional[CongestionClassifier] = None,
        history_limit: int = 120,
    ) -> None:
        self.counter = counter or VehicleCounter()
        self.density_calculator = density_calculator or TrafficDensityCalculator()
        self.classifier = classifier or CongestionClassifier()
        self.history_limit = max(1, int(history_limit))
        self._history: dict[str, deque[dict[str, Any]]] = {}

    def process(
        self,
        camera_id: str,
        frame: np.ndarray,
        vision_result: dict[str, Any] | list[dict[str, Any]],
        roi: Optional[tuple[int, int, int, int]] = None,
        timestamp: Optional[str] = None,
    ) -> dict[str, Any]:
        """Compute analytics for *camera_id* from vision detection/tracking output."""
        if isinstance(vision_result, dict):
            tracks = vision_result.get("tracks", [])
        else:
            tracks = vision_result

        count_res = self.counter.update(camera_id, tracks)
        density_res = self.density_calculator.calculate(
            camera_id=camera_id,
            frame=frame,
            tracks=tracks,
            roi=roi,
        )
        congestion_res = self.classifier.classify(density_res["density_score"])

        ts = timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
        record = {
            "camera_id": camera_id,
            "timestamp": ts,
            "current_vehicle_count": count_res["current_count"],
            "cumulative_unique_count": count_res["cumulative_count"],
            "vehicle_distribution": count_res["current_distribution"],
            "cumulative_distribution": count_res["cumulative_distribution"],
            "roi_vehicle_count": density_res["roi_vehicle_count"],
            "road_occupancy_pct": density_res["occupancy_pct"],
            "density_score": congestion_res["density_score"],
            "congestion_category": congestion_res["congestion_category"],
        }

        if camera_id not in self._history:
            self._history[camera_id] = deque(maxlen=self.history_limit)
        self._history[camera_id].append(record)

        return record

    def get_history(self, camera_id: str, limit: int = 60) -> list[dict[str, Any]]:
        """Return timestamped analytics history for *camera_id* (oldest to newest)."""
        if camera_id not in self._history:
            return []
        items = list(self._history[camera_id])
        return items[-limit:] if limit > 0 else []

    def get_latest(self, camera_id: str) -> Optional[dict[str, Any]]:
        """Return the most recent analytics snapshot for *camera_id*, if any."""
        history = self._history.get(camera_id)
        if not history:
            return None
        return history[-1]
```

---
## `analytics/traffic_density.py`

```python
"""Road ROI occupancy and traffic density score calculation."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

import config


class TrafficDensityCalculator:
    """Calculates ROI vehicle count, road occupancy %, and density score."""

    def __init__(
        self,
        default_roi: tuple[int, int, int, int] = config.ROAD_ROI,
        ref_vehicles: int = config.CONGESTION_REF_VEHICLES,
        ref_occupancy_pct: float = config.CONGESTION_REF_OCCUPANCY_PCT,
    ) -> None:
        self.default_roi = default_roi
        self.ref_vehicles = max(1, int(ref_vehicles))
        self.ref_occupancy_pct = max(0.1, float(ref_occupancy_pct))

    @staticmethod
    def _is_valid_frame(frame: Any) -> bool:
        return (
            isinstance(frame, np.ndarray)
            and frame.size > 0
            and frame.ndim == 3
        )

    def calculate(
        self,
        camera_id: str,
        frame: np.ndarray,
        tracks: list[dict[str, Any]],
        roi: Optional[tuple[int, int, int, int]] = None,
    ) -> dict[str, Any]:
        """Compute ROI occupancy and density score for *camera_id*."""
        active_roi = roi if roi is not None else self.default_roi
        rx1, ry1, rx2, ry2 = active_roi

        if not self._is_valid_frame(frame):
            return {
                "camera_id": camera_id,
                "roi": active_roi,
                "roi_area": 0,
                "roi_vehicle_count": 0,
                "occupancy_pct": 0.0,
                "density_score": 0.0,
            }

        frame_h, frame_w = frame.shape[:2]
        cx1 = max(0, min(frame_w, int(rx1)))
        cy1 = max(0, min(frame_h, int(ry1)))
        cx2 = max(0, min(frame_w, int(rx2)))
        cy2 = max(0, min(frame_h, int(ry2)))

        roi_w = cx2 - cx1
        roi_h = cy2 - cy1
        roi_area = roi_w * roi_h

        if roi_w <= 0 or roi_h <= 0 or roi_area <= 0:
            return {
                "camera_id": camera_id,
                "roi": (cx1, cy1, cx2, cy2),
                "roi_area": 0,
                "roi_vehicle_count": 0,
                "occupancy_pct": 0.0,
                "density_score": 0.0,
            }

        roi_vehicle_count = 0
        occupied_area = 0.0

        for trk in tracks:
            centroid = trk.get("centroid")
            bbox = trk.get("bbox")
            if centroid is None or bbox is None:
                continue

            cent_x, cent_y = centroid
            if not (cx1 <= cent_x <= cx2 and cy1 <= cent_y <= cy2):
                continue

            roi_vehicle_count += 1
            vx, vy, vw, vh = bbox
            ix1 = max(cx1, vx)
            iy1 = max(cy1, vy)
            ix2 = min(cx2, vx + vw)
            iy2 = min(cy2, vy + vh)
            if ix2 > ix1 and iy2 > iy1:
                occupied_area += float((ix2 - ix1) * (iy2 - iy1))

        occupancy_pct = min(100.0, round((occupied_area / float(roi_area)) * 100.0, 2))

        count_score = min(100.0, (roi_vehicle_count / float(self.ref_vehicles)) * 100.0)
        occ_score = min(100.0, (occupancy_pct / self.ref_occupancy_pct) * 100.0)
        density_score = round(0.6 * count_score + 0.4 * occ_score, 2)

        return {
            "camera_id": camera_id,
            "roi": (cx1, cy1, cx2, cy2),
            "roi_area": int(roi_area),
            "roi_vehicle_count": roi_vehicle_count,
            "occupancy_pct": occupancy_pct,
            "density_score": density_score,
        }
```

---
## `analytics/vehicle_count.py`

```python
"""Vehicle counting and category distribution per camera."""

from __future__ import annotations

from typing import Any

import config


class VehicleCounter:
    """Tracks current and cumulative unique vehicle counts per camera."""

    def __init__(self) -> None:
        self._seen_ids: dict[str, set[str]] = {}
        self._cumulative_by_type: dict[str, dict[str, int]] = {}

    def _ensure_camera(self, camera_id: str) -> None:
        if camera_id not in self._seen_ids:
            self._seen_ids[camera_id] = set()
            self._cumulative_by_type[camera_id] = {
                cat: 0 for cat in config.VEHICLE_CATEGORIES
            }

    def update(self, camera_id: str, tracks: list[dict[str, Any]]) -> dict[str, Any]:
        """Count current and unique tracked vehicles for *camera_id*."""
        self._ensure_camera(camera_id)

        current_dist = {cat: 0 for cat in config.VEHICLE_CATEGORIES}
        seen_in_frame: set[str] = set()

        for trk in tracks:
            track_id = trk["track_id"]
            vtype = trk.get("vehicle_type", "car")
            if vtype not in current_dist:
                current_dist[vtype] = 0

            # Guard against duplicate track_id within the same frame payload
            if track_id not in seen_in_frame:
                seen_in_frame.add(track_id)
                current_dist[vtype] += 1

            if track_id not in self._seen_ids[camera_id]:
                self._seen_ids[camera_id].add(track_id)
                self._cumulative_by_type[camera_id].setdefault(vtype, 0)
                self._cumulative_by_type[camera_id][vtype] += 1

        return {
            "camera_id": camera_id,
            "current_count": len(seen_in_frame),
            "cumulative_count": len(self._seen_ids[camera_id]),
            "current_distribution": current_dist,
            "cumulative_distribution": dict(self._cumulative_by_type[camera_id]),
        }
```

---
## `app.py`

```python
"""Flask backend and real-time analytics service for CityVision AI."""

from __future__ import annotations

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
        enable_ocr: bool = True,
        anpr_rescan_frames: int = 20,
        sighting_cooldown_seconds: Optional[float] = None,
    ) -> None:
        self.db_manager = DatabaseManager(db_path=db_path)
        self.simulator = TrafficSimulator(seed=seed)
        self.vision = MultiCameraVision()
        self.analytics = TrafficAnalyticsEngine(history_limit=90)
        self.anpr_processor = ANPRProcessor(
            enable_ocr=enable_ocr,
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
        self._last_scanned_tick: dict[tuple[str, str], int] = {}
        self._latest_jpegs: dict[str, bytes] = {}
        self._latest_analytics: dict[str, dict[str, Any]] = {}
        self._recent_plates: deque[dict[str, Any]] = deque(maxlen=20)

        self._compute_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Run one initial tick without blocking startup on EasyOCR initialization.
        self.step_once(run_anpr=False)

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, interval_seconds: float = 0.09) -> None:
        """Start the controlled background processing thread (idempotent)."""
        if self._running:
            return
        self._running = True

        def _worker() -> None:
            while self._running:
                try:
                    self.step_once()
                except Exception:
                    # Keep worker resilient if a transient frame issue occurs.
                    pass
                time.sleep(interval_seconds)

        self._thread = threading.Thread(
            target=_worker,
            daemon=True,
            name="CityVisionWorker",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the background processing thread safely."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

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
                for plate_item in new_plates:
                    self._recent_plates.appendleft(plate_item)

    def get_frame_jpeg(self, camera_id: str) -> Optional[bytes]:
        """Return latest encoded JPEG frame bytes for *camera_id*."""
        with self._state_lock:
            return self._latest_jpegs.get(camera_id)

    def get_analytics_summary(self) -> dict[str, Any]:
        """Return aggregated and per-camera live analytics."""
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
    enable_ocr: bool = True,
    seed: Optional[int] = None,
) -> Flask:
    """Create and configure the CityVision AI Flask application."""
    app = Flask(__name__)

    service = CityVisionService(
        db_path=db_path,
        seed=seed,
        enable_ocr=enable_ocr,
    )
    app.extensions["cityvision"] = service

    if start_worker:
        service.start()

    @app.route("/")
    def dashboard() -> str:
        return render_template(
            "dashboard.html",
            cameras=config.CAMERAS,
            conditions=TRAFFIC_CONDITIONS,
        )

    @app.route("/api/health")
    def health() -> Response:
        return jsonify(
            {
                "status": "ok",
                "worker_running": service.is_running,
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
        return Response(jpeg, mimetype="image/jpeg")

    @app.route("/video_feed/<camera_id>")
    def video_feed(camera_id: str) -> Any:
        if camera_id not in config.CAMERAS:
            return jsonify({"error": f"Unknown camera '{camera_id}'"}), 404

        def _generate():
            while True:
                jpeg = service.get_frame_jpeg(camera_id)
                if jpeg is not None:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                    )
                time.sleep(0.09)

        return Response(
            _generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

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


if __name__ == "__main__":
    debug_mode = False
    should_start_worker = (not debug_mode) or (os.environ.get("WERKZEUG_RUN_MAIN") == "true")
    flask_app = create_app(start_worker=should_start_worker)
    flask_app.run(host="127.0.0.1", port=5000, debug=debug_mode, threaded=True)
```

---
## `config.py`

```python
"""Central configuration for CityVision AI."""

from pathlib import Path

# Base project directory
BASE_DIR = Path(__file__).resolve().parent

# SQLite database path
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "cityvision.db"

# Simulated camera definitions (3 urban junctions)
CAMERAS = {
    "CAM-01": {
        "name": "MG Road Junction",
        "location": "Central Business District",
        "width": 800,
        "height": 450,
        "fps": 15,
    },
    "CAM-02": {
        "name": "Silk Board Flyover",
        "location": "South Ring Corridor",
        "width": 800,
        "height": 450,
        "fps": 15,
    },
    "CAM-03": {
        "name": "Indiranagar 100ft Road",
        "location": "East Metro Crossing",
        "width": 800,
        "height": 450,
        "fps": 15,
    },
}

# Supported vehicle categories
VEHICLE_CATEGORIES = [
    "car",
    "bike",
    "bus",
    "truck",
    "auto_rickshaw",
]

# Traffic density classification thresholds (active vehicles per camera)
DENSITY_THRESHOLDS = {
    "LOW_MAX": 5,       # 0 to 5 vehicles -> LOW
    "MODERATE_MAX": 10, # 6 to 10 vehicles -> MODERATE
    # > 10 vehicles -> HEAVY
}

# Default road Region of Interest (x1, y1, x2, y2) for 800x450 simulated frames
ROAD_ROI = (0, 78, 800, 416)

# Congestion score thresholds (0.0 to 100.0 scale)
CONGESTION_SCORE_THRESHOLDS = {
    "LOW_MAX": 35.0,       # < 35.0 -> LOW
    "MODERATE_MAX": 65.0,  # 35.0 to 65.0 -> MODERATE
    # > 65.0 -> HEAVY
}
CONGESTION_REF_VEHICLES = 12
CONGESTION_REF_OCCUPANCY_PCT = 15.0

# Vision settings ("opencv" by default; "yolo" optional in later steps)
DEFAULT_DETECTOR_MODE = "opencv"

# Per-camera, per-vehicle cooldown (seconds) for recording vehicle_sightings rows
SIGHTING_COOLDOWN_SECONDS = 15.0


def get_camera_location(camera_id: str) -> str:
    """Return a human-readable location string for *camera_id*."""
    cam = CAMERAS.get(camera_id)
    if not cam:
        return "Unknown Location"
    return f"{cam['name']} ({cam['location']})"
```

---
## `database/__init__.py`

```python
"""SQLite database management package."""
```

---
## `database/db_manager.py`

```python
"""SQLite database manager for synthetic stolen vehicles and alert logs.

All seeded records and generated alerts are synthetic test data for the
CityVision AI mini project.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import config
from simulator.plate_generator import normalize_plate

# Fictional synthetic test stolen-vehicle records (12 records across KA, MH, TN, KL)
SYNTHETIC_STOLEN_VEHICLES: list[tuple[str, str, str, str]] = [
    ("KA 01 AB 1042", "car", "2022-03-14", "STOLEN"),
    ("KA 05 MJ 4821", "bike", "2023-07-22", "STOLEN"),
    ("KA 03 EF 7730", "auto_rickshaw", "2021-11-05", "STOLEN"),
    ("MH 12 CD 3391", "car", "2020-08-19", "STOLEN"),
    ("MH 02 PQ 8814", "truck", "2019-05-30", "STOLEN"),
    ("MH 14 XY 2507", "bike", "2024-01-12", "STOLEN"),
    ("TN 09 GH 6128", "bus", "2020-12-03", "STOLEN"),
    ("TN 01 KL 9045", "car", "2023-04-17", "STOLEN"),
    ("TN 37 RS 1189", "auto_rickshaw", "2022-09-25", "STOLEN"),
    ("KL 07 UV 5562", "car", "2021-06-11", "STOLEN"),
    ("KL 01 WX 3094", "bike", "2023-10-08", "STOLEN"),
    ("KL 11 ZN 7416", "truck", "2022-02-27", "STOLEN"),
]


class DatabaseManager:
    """Manages SQLite persistence for stolen vehicles and traffic alerts."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        seed_defaults: bool = True,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_tables()
        if seed_defaults:
            self.seed_synthetic_stolen_vehicles()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with dictionary-like row access."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_tables(self) -> None:
        """Create required database tables if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stolen_vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL UNIQUE,
                    vehicle_type TEXT NOT NULL,
                    registration_date TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'STOLEN',
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    alert_status TEXT NOT NULL DEFAULT 'ACTIVE',
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    permanent_vehicle_id TEXT NOT NULL UNIQUE,
                    plate_number TEXT NOT NULL UNIQUE,
                    vehicle_type TEXT NOT NULL DEFAULT 'unknown',
                    vehicle_type_source TEXT NOT NULL DEFAULT 'unknown',
                    created_at TEXT NOT NULL,
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vehicles_plate
                ON vehicles (plate_number)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicle_sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    permanent_vehicle_id TEXT,
                    plate_number TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    camera_location TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    ocr_confidence REAL,
                    recognition_method TEXT NOT NULL,
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vehicle_sightings_plate_time
                ON vehicle_sightings (plate_number, timestamp, id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vehicle_sightings_plate_cam_time
                ON vehicle_sightings (plate_number, camera_id, timestamp, id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS missing_vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    permanent_vehicle_id TEXT,
                    plate_number TEXT NOT NULL UNIQUE,
                    vehicle_type TEXT NOT NULL DEFAULT 'unknown',
                    reported_at TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'MISSING',
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            self._migrate_tables(conn)
            conn.commit()

    def _migrate_tables(self, conn: sqlite3.Connection) -> None:
        """Safely migrate existing tables and backfill permanent vehicle IDs."""
        sighting_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(vehicle_sightings)").fetchall()
        }
        if "permanent_vehicle_id" not in sighting_cols:
            conn.execute("ALTER TABLE vehicle_sightings ADD COLUMN permanent_vehicle_id TEXT")

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_vehicle_sightings_perm_id
            ON vehicle_sightings (permanent_vehicle_id, timestamp, id)
            """
        )

        missing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(missing_vehicles)").fetchall()
        }
        if "permanent_vehicle_id" not in missing_cols:
            conn.execute("ALTER TABLE missing_vehicles ADD COLUMN permanent_vehicle_id TEXT")

        # Backfill permanent vehicle IDs on any legacy vehicle_sightings rows
        unlinked_sightings = conn.execute(
            """
            SELECT id, plate_number, vehicle_type
            FROM vehicle_sightings
            WHERE permanent_vehicle_id IS NULL OR permanent_vehicle_id = ''
            ORDER BY id ASC
            """
        ).fetchall()
        for row in unlinked_sightings:
            norm = normalize_plate(row["plate_number"])
            if not norm:
                continue
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                norm,
                vehicle_type=row["vehicle_type"],
                is_ground_truth=False,
            )
            conn.execute(
                """
                UPDATE vehicle_sightings
                SET permanent_vehicle_id = ?, plate_number = ?, vehicle_type = ?
                WHERE id = ?
                """,
                (
                    vehicle["permanent_vehicle_id"],
                    vehicle["plate_number"],
                    vehicle["vehicle_type"],
                    row["id"],
                ),
            )

        # Backfill permanent vehicle IDs on any legacy missing_vehicles rows
        unlinked_missing = conn.execute(
            """
            SELECT id, plate_number, vehicle_type
            FROM missing_vehicles
            WHERE permanent_vehicle_id IS NULL OR permanent_vehicle_id = ''
            ORDER BY id ASC
            """
        ).fetchall()
        for row in unlinked_missing:
            norm = normalize_plate(row["plate_number"])
            if not norm:
                continue
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                norm,
                vehicle_type=row["vehicle_type"],
                is_ground_truth=False,
            )
            conn.execute(
                """
                UPDATE missing_vehicles
                SET permanent_vehicle_id = ?, plate_number = ?, vehicle_type = ?
                WHERE id = ?
                """,
                (
                    vehicle["permanent_vehicle_id"],
                    vehicle["plate_number"],
                    vehicle["vehicle_type"],
                    row["id"],
                ),
            )

    def _get_or_create_vehicle_conn(
        self,
        conn: sqlite3.Connection,
        normalized_plate: str,
        vehicle_type: Optional[str] = None,
        is_ground_truth: bool = False,
    ) -> dict[str, Any]:
        """Resolve or create the permanent vehicle identity for *normalized_plate*."""
        incoming_type = (vehicle_type or "unknown").strip().lower() or "unknown"

        stolen_row = conn.execute(
            """
            SELECT vehicle_type
            FROM stolen_vehicles
            WHERE plate_number = ?
            LIMIT 1
            """,
            (normalized_plate,),
        ).fetchone()
        stolen_type = (
            stolen_row["vehicle_type"].strip().lower()
            if stolen_row is not None and stolen_row["vehicle_type"]
            else None
        )

        existing = conn.execute(
            """
            SELECT
                id,
                permanent_vehicle_id,
                plate_number,
                vehicle_type,
                vehicle_type_source,
                created_at,
                data_source
            FROM vehicles
            WHERE plate_number = ?
            """,
            (normalized_plate,),
        ).fetchone()

        if existing is not None:
            current_type = (existing["vehicle_type"] or "unknown").strip().lower()
            current_source = (existing["vehicle_type_source"] or "unknown").strip().lower()
            new_type = current_type
            new_source = current_source

            # Authoritative ground truth may upgrade unknown/heuristic records,
            # while uncertain/heuristic detections never overwrite an existing reliable type.
            if is_ground_truth and incoming_type != "unknown":
                if current_source != "ground_truth" or current_type == "unknown":
                    new_type = incoming_type
                    new_source = "ground_truth"
            elif current_type == "unknown":
                if stolen_type and stolen_type != "unknown":
                    new_type = stolen_type
                    new_source = "stolen_registry"
                elif incoming_type != "unknown":
                    new_type = incoming_type
                    new_source = "vision_detection"
            elif current_source == "vision_detection" and stolen_type and stolen_type != "unknown":
                new_type = stolen_type
                new_source = "stolen_registry"

            if new_type != current_type or new_source != current_source:
                conn.execute(
                    """
                    UPDATE vehicles
                    SET vehicle_type = ?, vehicle_type_source = ?
                    WHERE id = ?
                    """,
                    (new_type, new_source, existing["id"]),
                )
                conn.execute(
                    """
                    UPDATE vehicle_sightings
                    SET vehicle_type = ?
                    WHERE permanent_vehicle_id = ?
                    """,
                    (new_type, existing["permanent_vehicle_id"]),
                )
                existing = conn.execute(
                    """
                    SELECT
                        id,
                        permanent_vehicle_id,
                        plate_number,
                        vehicle_type,
                        vehicle_type_source,
                        created_at,
                        data_source
                    FROM vehicles
                    WHERE id = ?
                    """,
                    (existing["id"],),
                ).fetchone()

            return dict(existing)

        if is_ground_truth and incoming_type != "unknown":
            resolved_type = incoming_type
            resolved_source = "ground_truth"
        elif stolen_type and stolen_type != "unknown":
            resolved_type = stolen_type
            resolved_source = "stolen_registry"
        elif incoming_type != "unknown":
            resolved_type = incoming_type
            resolved_source = "vision_detection"
        else:
            resolved_type = "unknown"
            resolved_source = "unknown"

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        temp_id = f"__PENDING_{normalized_plate}"
        cursor = conn.execute(
            """
            INSERT INTO vehicles (
                permanent_vehicle_id,
                plate_number,
                vehicle_type,
                vehicle_type_source,
                created_at,
                data_source
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                temp_id,
                normalized_plate,
                resolved_type,
                resolved_source,
                created_at,
                "SYNTHETIC_TEST_DATA",
            ),
        )
        row_id = cursor.lastrowid
        perm_id = f"PVEH-{row_id:04d}"
        conn.execute(
            """
            UPDATE vehicles
            SET permanent_vehicle_id = ?
            WHERE id = ?
            """,
            (perm_id, row_id),
        )
        row = conn.execute(
            """
            SELECT
                id,
                permanent_vehicle_id,
                plate_number,
                vehicle_type,
                vehicle_type_source,
                created_at,
                data_source
            FROM vehicles
            WHERE id = ?
            """,
            (row_id,),
        ).fetchone()
        return dict(row)

    def get_vehicle(self, plate_number: str) -> Optional[dict[str, Any]]:
        """Return the permanent vehicle identity record for *plate_number*, or None."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    id,
                    permanent_vehicle_id,
                    plate_number,
                    vehicle_type,
                    vehicle_type_source,
                    created_at,
                    data_source
                FROM vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()
        return dict(row) if row is not None else None

    def seed_synthetic_stolen_vehicles(self) -> int:
        """Insert default fictional stolen-vehicle records without duplicates."""
        inserted = 0
        for plate, vehicle_type, reg_date, status in SYNTHETIC_STOLEN_VEHICLES:
            if self.add_stolen_vehicle(plate, vehicle_type, reg_date, status):
                inserted += 1
        return inserted

    def add_stolen_vehicle(
        self,
        plate_number: str,
        vehicle_type: str,
        registration_date: str,
        status: str = "STOLEN",
    ) -> bool:
        """Insert a synthetic stolen vehicle record.

        Returns True if inserted, or False if the plate already exists.
        """
        normalized = normalize_plate(plate_number)
        vtype = vehicle_type.strip().lower()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO stolen_vehicles (
                    plate_number, vehicle_type, registration_date, status, data_source
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    normalized,
                    vtype,
                    registration_date.strip(),
                    status.strip().upper(),
                    "SYNTHETIC_TEST_DATA",
                ),
            )
            inserted = cursor.rowcount > 0
            if inserted and vtype and vtype != "unknown":
                existing_veh = conn.execute(
                    """
                    SELECT id, permanent_vehicle_id, vehicle_type_source
                    FROM vehicles
                    WHERE plate_number = ?
                    """,
                    (normalized,),
                ).fetchone()
                if existing_veh is not None and existing_veh["vehicle_type_source"] in (
                    "unknown",
                    "vision_detection",
                ):
                    conn.execute(
                        """
                        UPDATE vehicles
                        SET vehicle_type = ?, vehicle_type_source = 'stolen_registry'
                        WHERE id = ?
                        """,
                        (vtype, existing_veh["id"]),
                    )
                    conn.execute(
                        """
                        UPDATE vehicle_sightings
                        SET vehicle_type = ?
                        WHERE permanent_vehicle_id = ?
                        """,
                        (vtype, existing_veh["permanent_vehicle_id"]),
                    )
            conn.commit()
            return inserted

    def get_stolen_vehicles(self) -> list[dict[str, Any]]:
        """Return all synthetic stolen vehicle records."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, plate_number, vehicle_type, registration_date, status, data_source
                FROM stolen_vehicles
                ORDER BY id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def check_plate(self, plate_number: str, camera_id: str) -> dict[str, Any]:
        """Check whether *plate_number* matches a stolen vehicle record.

        If matched, creates an alert record in the alerts table and returns
        a STOLEN_ALERT dictionary. Otherwise returns a NORMAL status dictionary.
        """
        normalized = normalize_plate(plate_number)
        with self._connect() as conn:
            match = conn.execute(
                """
                SELECT id, plate_number, vehicle_type, registration_date, status, data_source
                FROM stolen_vehicles
                WHERE plate_number = ? AND status = 'STOLEN'
                """,
                (normalized,),
            ).fetchone()

            if match is None:
                return {
                    "matched": False,
                    "status": "NORMAL",
                    "plate_number": normalized,
                    "camera_id": camera_id,
                }

            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            cursor = conn.execute(
                """
                INSERT INTO alerts (
                    plate_number, camera_id, timestamp, alert_status, data_source
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (normalized, camera_id, timestamp, "ACTIVE", "SYNTHETIC_TEST_DATA"),
            )
            conn.commit()

            return {
                "matched": True,
                "status": "STOLEN_ALERT",
                "alert_id": cursor.lastrowid,
                "plate_number": match["plate_number"],
                "vehicle_type": match["vehicle_type"],
                "registration_date": match["registration_date"],
                "camera_id": camera_id,
                "timestamp": timestamp,
                "alert_status": "ACTIVE",
                "data_source": match["data_source"],
            }

    def get_alerts(
        self,
        limit: int = 50,
        camera_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve alert history ordered from newest to oldest."""
        with self._connect() as conn:
            if camera_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, plate_number, camera_id, timestamp, alert_status, data_source
                    FROM alerts
                    WHERE camera_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (camera_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, plate_number, camera_id, timestamp, alert_status, data_source
                    FROM alerts
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _parse_iso_timestamp(ts: str) -> Optional[datetime]:
        """Parse an ISO-8601 timestamp string into an aware UTC datetime."""
        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def record_sighting(
        self,
        plate_number: str,
        camera_id: str,
        track_id: str,
        vehicle_type: str = "unknown",
        recognition_method: str = "synthetic_fallback",
        ocr_confidence: Optional[float] = None,
        camera_location: Optional[str] = None,
        timestamp: Optional[str] = None,
        cooldown_seconds: float = 0.0,
        data_source: str = "SYNTHETIC_TEST_DATA",
        is_ground_truth: bool = False,
    ) -> dict[str, Any]:
        """Record a vehicle sighting in SQLite linked to a permanent vehicle ID."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            raise ValueError("plate_number must not be empty")

        cam_id = camera_id.strip()
        if not cam_id:
            raise ValueError("camera_id must not be empty")

        trk_id = track_id.strip()
        if not trk_id:
            raise ValueError("track_id must not be empty")

        loc = (
            camera_location.strip()
            if camera_location and camera_location.strip()
            else config.get_camera_location(cam_id)
        )
        ts = (
            timestamp.strip()
            if timestamp and timestamp.strip()
            else datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        vtype = (vehicle_type or "unknown").strip().lower()
        method = (recognition_method or "synthetic_fallback").strip().lower()
        conf = round(float(ocr_confidence), 4) if ocr_confidence is not None else None
        source = (data_source or "SYNTHETIC_TEST_DATA").strip()
        cooldown = max(0.0, float(cooldown_seconds))

        with self._connect() as conn:
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                normalized,
                vehicle_type=vtype,
                is_ground_truth=is_ground_truth,
            )
            perm_id = vehicle["permanent_vehicle_id"]
            canonical_vtype = vehicle["vehicle_type"]

            if cooldown > 0.0:
                prev = conn.execute(
                    """
                    SELECT id, timestamp
                    FROM vehicle_sightings
                    WHERE plate_number = ? AND camera_id = ?
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (normalized, cam_id),
                ).fetchone()
                if prev is not None:
                    prev_dt = self._parse_iso_timestamp(prev["timestamp"])
                    curr_dt = self._parse_iso_timestamp(ts)
                    if prev_dt is not None and curr_dt is not None:
                        elapsed = (curr_dt - prev_dt).total_seconds()
                        if 0.0 <= elapsed < cooldown:
                            conn.commit()
                            return {
                                "recorded": False,
                                "suppressed": True,
                                "sighting_id": prev["id"],
                                "permanent_vehicle_id": perm_id,
                                "plate_number": normalized,
                                "vehicle_type": canonical_vtype,
                                "camera_id": cam_id,
                                "camera_location": loc,
                                "timestamp": ts,
                            }

            cursor = conn.execute(
                """
                INSERT INTO vehicle_sightings (
                    permanent_vehicle_id,
                    plate_number,
                    camera_id,
                    camera_location,
                    timestamp,
                    track_id,
                    vehicle_type,
                    ocr_confidence,
                    recognition_method,
                    data_source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    perm_id,
                    normalized,
                    cam_id,
                    loc,
                    ts,
                    trk_id,
                    canonical_vtype,
                    conf,
                    method,
                    source,
                ),
            )
            conn.commit()
            sighting_id = cursor.lastrowid

        return {
            "recorded": True,
            "suppressed": False,
            "sighting_id": sighting_id,
            "id": sighting_id,
            "permanent_vehicle_id": perm_id,
            "plate_number": normalized,
            "camera_id": cam_id,
            "camera_location": loc,
            "timestamp": ts,
            "track_id": trk_id,
            "vehicle_type": canonical_vtype,
            "ocr_confidence": conf,
            "recognition_method": method,
            "data_source": source,
        }

    def get_vehicle_history(self, plate_number: str) -> list[dict[str, Any]]:
        """Return complete chronological sightings for *plate_number* (oldest first)."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.id,
                    COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                    s.plate_number,
                    s.camera_id,
                    s.camera_location,
                    s.timestamp,
                    s.track_id,
                    COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                    s.ocr_confidence,
                    s.recognition_method,
                    s.data_source
                FROM vehicle_sightings s
                LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                WHERE s.plate_number = ?
                ORDER BY s.timestamp ASC, s.id ASC
                """,
                (normalized,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_latest_sighting(self, plate_number: str) -> Optional[dict[str, Any]]:
        """Return the latest recorded sighting for *plate_number*, or None."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    s.id,
                    COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                    s.plate_number,
                    s.camera_id,
                    s.camera_location,
                    s.timestamp,
                    s.track_id,
                    COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                    s.ocr_confidence,
                    s.recognition_method,
                    s.data_source
                FROM vehicle_sightings s
                LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                WHERE s.plate_number = ?
                ORDER BY s.timestamp DESC, s.id DESC
                LIMIT 1
                """,
                (normalized,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_recent_sightings(
        self,
        limit: int = 50,
        camera_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve recent vehicle sightings ordered from newest to oldest."""
        with self._connect() as conn:
            if camera_id is not None:
                rows = conn.execute(
                    """
                    SELECT
                        s.id,
                        COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                        s.plate_number,
                        s.camera_id,
                        s.camera_location,
                        s.timestamp,
                        s.track_id,
                        COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                        s.ocr_confidence,
                        s.recognition_method,
                        s.data_source
                    FROM vehicle_sightings s
                    LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                    WHERE s.camera_id = ?
                    ORDER BY s.timestamp DESC, s.id DESC
                    LIMIT ?
                    """,
                    (camera_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        s.id,
                        COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                        s.plate_number,
                        s.camera_id,
                        s.camera_location,
                        s.timestamp,
                        s.track_id,
                        COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                        s.ocr_confidence,
                        s.recognition_method,
                        s.data_source
                    FROM vehicle_sightings s
                    LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                    ORDER BY s.timestamp DESC, s.id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def report_missing_vehicle(
        self,
        plate_number: str,
        vehicle_type: Optional[str] = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Mark a synthetic test vehicle as reported missing in SQLite."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            raise ValueError("plate_number must not be empty")

        reported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        clean_notes = (notes or "").strip()
        incoming_type = (vehicle_type or "").strip().lower() or None

        with self._connect() as conn:
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                normalized,
                vehicle_type=incoming_type,
                is_ground_truth=False,
            )
            perm_id = vehicle["permanent_vehicle_id"]
            resolved_type = vehicle["vehicle_type"]

            existing = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()

            if existing is None:
                conn.execute(
                    """
                    INSERT INTO missing_vehicles (
                        permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        perm_id,
                        normalized,
                        resolved_type,
                        reported_at,
                        clean_notes,
                        "MISSING",
                        "SYNTHETIC_TEST_DATA",
                    ),
                )
                newly_reported = True
            else:
                updated_notes = clean_notes if clean_notes else existing["notes"]
                conn.execute(
                    """
                    UPDATE missing_vehicles
                    SET permanent_vehicle_id = ?,
                        vehicle_type = ?,
                        notes = ?,
                        status = 'MISSING'
                    WHERE plate_number = ?
                    """,
                    (perm_id, resolved_type, updated_notes, normalized),
                )
                newly_reported = existing["status"] != "MISSING"
            conn.commit()

            row = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()

        report = dict(row) if row is not None else {}
        report["newly_reported"] = newly_reported
        return report

    def get_missing_vehicle(self, plate_number: str) -> Optional[dict[str, Any]]:
        """Return missing-vehicle report record for *plate_number*, or None."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_missing_vehicles(self) -> list[dict[str, Any]]:
        """Return all reported missing synthetic vehicles ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def search_vehicle(self, plate_number: str) -> dict[str, Any]:
        """Search permanent vehicle identity, sightings, and missing status for *plate_number*."""
        normalized = normalize_plate(plate_number)
        vehicle_record = self.get_vehicle(normalized)
        sightings = self.get_vehicle_history(normalized)
        missing_report = self.get_missing_vehicle(normalized)

        is_stolen = False
        if normalized:
            with self._connect() as conn:
                stolen_row = conn.execute(
                    """
                    SELECT 1 FROM stolen_vehicles
                    WHERE plate_number = ? AND status = 'STOLEN'
                    LIMIT 1
                    """,
                    (normalized,),
                ).fetchone()
                is_stolen = stolen_row is not None

        first_sighting = sightings[0] if sightings else None
        latest_sighting = sightings[-1] if sightings else None

        permanent_vehicle_id = (
            vehicle_record["permanent_vehicle_id"]
            if vehicle_record is not None
            else (latest_sighting.get("permanent_vehicle_id") if latest_sighting else None)
        )

        vehicle_type: Optional[str] = None
        if vehicle_record is not None:
            vehicle_type = vehicle_record["vehicle_type"]
        elif latest_sighting is not None:
            vehicle_type = latest_sighting["vehicle_type"]
        elif missing_report is not None:
            vehicle_type = missing_report["vehicle_type"]

        return {
            "query": plate_number,
            "permanent_vehicle_id": permanent_vehicle_id,
            "plate_number": normalized,
            "found": len(sightings) > 0,
            "vehicle_type": vehicle_type,
            "vehicle_type_source": vehicle_record["vehicle_type_source"] if vehicle_record else None,
            "total_sightings": len(sightings),
            "first_sighting": first_sighting,
            "latest_sighting": latest_sighting,
            "latest_camera_id": latest_sighting["camera_id"] if latest_sighting else None,
            "latest_camera_location": latest_sighting["camera_location"] if latest_sighting else None,
            "location_disclaimer": (
                "Historical record only: latest recorded camera sighting, not the vehicle's current location."
                if latest_sighting
                else None
            ),
            "reported_missing": (
                missing_report is not None and missing_report.get("status") == "MISSING"
            ),
            "missing_report": missing_report,
            "is_stolen_watchlist": is_stolen,
            "sightings": sightings,
            "data_source": "SYNTHETIC_TEST_DATA",
        }
```

---
## `requirements.txt`

```text
Flask>=3.0.0
opencv-python>=4.9.0
numpy>=1.26.0
pytest>=8.0.0
easyocr>=1.7.0
```

---
## `simulator/__init__.py`

```python
"""Synthetic traffic simulation package."""
```

---
## `simulator/plate_generator.py`

```python
"""Synthetic Indian-style number plate generator and validator.

All generated plates are fictional and intended solely for synthetic
traffic simulation and testing.
"""

from __future__ import annotations

import random
import re
from typing import Iterable, Optional

SUPPORTED_STATES = ("KA", "MH", "TN", "KL")

# Letters excluding I and O to avoid visual ambiguity with 1 and 0 during OCR.
PLATE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

# Canonical format: "KA 01 AB 1234" (1 or 2 series letters supported in validation).
PLATE_PATTERN = re.compile(r"^(KA|MH|TN|KL)\s+(\d{2})\s+([A-Z]{1,2})\s+(\d{4})$")
COMPACT_PLATE_PATTERN = re.compile(r"^(KA|MH|TN|KL)[\s\-]?(\d{2})[\s\-]?([A-Z]{1,2})[\s\-]?(\d{4})$")
GENERIC_PLATE_PATTERN = re.compile(r"^([A-Z]{2})(\d{2})([A-Z]{1,2})(\d{4})$")


def normalize_plate(plate: str) -> str:
    """Normalize a plate string into canonical 'SS DD LL NNNN' format."""
    if not isinstance(plate, str):
        return ""
    stripped = plate.strip().upper()
    if not stripped:
        return ""
    cleaned = re.sub(r"[\s\-_.]+", "", stripped)
    match = COMPACT_PLATE_PATTERN.match(cleaned) or GENERIC_PLATE_PATTERN.match(cleaned)
    if not match:
        return " ".join(stripped.split())
    state, rto, series, number = match.groups()
    return f"{state} {rto} {series} {number}"


def validate_plate(plate: str) -> bool:
    """Return True if *plate* matches a supported Indian registration format."""
    if not isinstance(plate, str) or not plate.strip():
        return False
    normalized = normalize_plate(plate)
    match = PLATE_PATTERN.match(normalized)
    if not match:
        return False
    _, rto, _, number = match.groups()
    # RTO codes 01-99 and registration numbers 0001-9999 are valid.
    return rto != "00" and number != "0000"


class PlateGenerator:
    """Generates unique fictional Indian-style registration plates."""

    def __init__(
        self,
        existing_plates: Optional[Iterable[str]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._issued: set[str] = set()
        if existing_plates:
            for plate in existing_plates:
                self._issued.add(normalize_plate(plate))

    @property
    def issued_count(self) -> int:
        """Return the number of unique plates tracked by this generator."""
        return len(self._issued)

    def generate(self, state: Optional[str] = None, max_attempts: int = 1000) -> str:
        """Generate a unique fictional Indian plate for KA, MH, TN, or KL."""
        if state is not None:
            state = state.strip().upper()
            if state not in SUPPORTED_STATES:
                raise ValueError(
                    f"Unsupported state '{state}'. Expected one of {SUPPORTED_STATES}."
                )

        for _ in range(max_attempts):
            chosen_state = state or self._rng.choice(SUPPORTED_STATES)
            rto_code = f"{self._rng.randint(1, 75):02d}"
            series = "".join(self._rng.choices(PLATE_LETTERS, k=2))
            number = f"{self._rng.randint(1, 9999):04d}"
            plate = f"{chosen_state} {rto_code} {series} {number}"

            if plate not in self._issued:
                self._issued.add(plate)
                return plate

        raise RuntimeError("Unable to generate a unique plate within max_attempts.")


# Default module-level generator for convenient single calls.
_default_generator = PlateGenerator()


def generate_plate(state: Optional[str] = None) -> str:
    """Generate a unique fictional Indian-style number plate."""
    return _default_generator.generate(state=state)
```

---
## `simulator/traffic_sim.py`

```python
"""3-camera synthetic traffic simulator using OpenCV.

Generates continuously updating synthetic road scenes for CAM-01, CAM-02,
and CAM-03 without real CCTV footage or internet access.
"""

from __future__ import annotations

import random
import threading
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

import config
from simulator.plate_generator import PlateGenerator, normalize_plate
from simulator.vehicles import VEHICLE_SPECS, Vehicle, VehicleIDGenerator

TRAFFIC_CONDITIONS = ("LOW", "MODERATE", "HEAVY")

# Target active vehicle counts and per-step spawn probability by condition.
CONDITION_PROFILES: dict[str, dict[str, Any]] = {
    "LOW": {"target_range": (2, 4), "spawn_prob": 0.18},
    "MODERATE": {"target_range": (6, 9), "spawn_prob": 0.42},
    "HEAVY": {"target_range": (11, 14), "spawn_prob": 0.72},
}

DEFAULT_CAMERA_CONDITIONS: dict[str, str] = {
    "CAM-01": "MODERATE",
    "CAM-02": "HEAVY",
    "CAM-03": "LOW",
}


class CameraSimulation:
    """Simulates traffic flow and OpenCV frame rendering for a single camera."""

    def __init__(
        self,
        camera_id: str,
        camera_cfg: dict[str, Any],
        id_generator: VehicleIDGenerator,
        plate_generator: PlateGenerator,
        rng: random.Random,
        condition: str = "MODERATE",
        test_stolen_plates: Optional[list[str]] = None,
        roaming_pool: Optional[list[tuple[str, str]]] = None,
        active_plates_fn: Optional[Callable[[], set[str]]] = None,
        plate_types: Optional[dict[str, str]] = None,
    ) -> None:
        self.camera_id = camera_id
        self.name = camera_cfg["name"]
        self.location = camera_cfg["location"]
        self.width = int(camera_cfg["width"])
        self.height = int(camera_cfg["height"])
        self.fps = int(camera_cfg["fps"])

        self._id_gen = id_generator
        self._plate_gen = plate_generator
        self._rng = rng
        self._test_stolen_plates = list(test_stolen_plates) if test_stolen_plates else []
        self._roaming_pool = roaming_pool
        self._active_plates_fn = active_plates_fn
        self._plate_types = plate_types if plate_types is not None else {}
        self.condition = "MODERATE"
        self.set_condition(condition)

        self.vehicles: list[Vehicle] = []
        self.frame_count = 0

        # Road geometry: 4 horizontal lanes (2 westbound, 2 eastbound).
        self._hud_height = 48
        self._road_top = 78
        self._road_bottom = self.height - 34
        lane_height = (self._road_bottom - self._road_top) / 4.0
        self._lanes = [
            {
                "index": idx,
                "center_y": int(self._road_top + lane_height * (idx + 0.5)),
                "direction": -1 if idx < 2 else 1,
            }
            for idx in range(4)
        ]

        self._base_road = self._build_road_background()
        self._seed_initial_vehicles()
        self.latest_frame = self.render_frame()

    def set_condition(self, condition: str) -> None:
        """Update the traffic density condition for this camera."""
        normalized = condition.strip().upper()
        if normalized not in TRAFFIC_CONDITIONS:
            raise ValueError(
                f"Invalid traffic condition '{condition}'. "
                f"Expected one of {TRAFFIC_CONDITIONS}."
            )
        self.condition = normalized

    def _build_road_background(self) -> np.ndarray:
        """Pre-render static asphalt, lane markings, and road shoulders."""
        canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Urban sidewalk / verge background
        canvas[:, :] = (42, 48, 42)
        # Top HUD bar background
        canvas[: self._hud_height, :] = (24, 28, 36)
        # Asphalt road surface
        canvas[self._road_top : self._road_bottom, :] = (54, 56, 60)

        # Outer white road edges
        cv2.line(canvas, (0, self._road_top), (self.width, self._road_top), (220, 220, 220), 2)
        cv2.line(canvas, (0, self._road_bottom), (self.width, self._road_bottom), (220, 220, 220), 2)

        # Center double yellow divider separating opposite directions
        mid_y = (self._road_top + self._road_bottom) // 2
        cv2.line(canvas, (0, mid_y - 3), (self.width, mid_y - 3), (0, 200, 245), 2)
        cv2.line(canvas, (0, mid_y + 3), (self.width, mid_y + 3), (0, 200, 245), 2)

        # Dashed white lane dividers
        lane_height = (self._road_bottom - self._road_top) / 4.0
        for divider_idx in (1, 3):
            y = int(self._road_top + lane_height * divider_idx)
            for x in range(10, self.width, 44):
                cv2.line(canvas, (x, y), (min(x + 22, self.width), y), (200, 200, 200), 2)

        return canvas

    def _seed_initial_vehicles(self) -> None:
        """Populate a few vehicles on startup so the first frame is active."""
        low, high = CONDITION_PROFILES[self.condition]["target_range"]
        initial_target = self._rng.randint(low, high)
        attempts = 0
        while len(self.vehicles) < initial_target and attempts < 40:
            attempts += 1
            x_override = self._rng.randint(40, self.width - 160)
            self._try_spawn_vehicle(x_override=x_override)

    def _lane_is_clear(self, lane_index: int, x: float, width: int, min_gap: int = 38) -> bool:
        """Check whether placing a vehicle at *x* avoids overlap in *lane_index*."""
        for veh in self.vehicles:
            if veh.lane_index != lane_index:
                continue
            if not (x + width + min_gap < veh.x or veh.x + veh.width + min_gap < x):
                return False
        return True

    def _try_spawn_vehicle(self, x_override: Optional[float] = None) -> Optional[Vehicle]:
        """Spawn a new vehicle in a clear lane if space permits."""
        lane = self._rng.choice(self._lanes)
        vtype = self._rng.choices(
            config.VEHICLE_CATEGORIES,
            weights=[0.38, 0.24, 0.10, 0.12, 0.16],
            k=1,
        )[0]
        spec = VEHICLE_SPECS[vtype]
        veh_w, veh_h = spec["size"]

        if x_override is not None:
            spawn_x = float(x_override)
        elif lane["direction"] == 1:
            spawn_x = float(-veh_w - self._rng.randint(5, 30))
        else:
            spawn_x = float(self.width + self._rng.randint(5, 30))

        if not self._lane_is_clear(lane["index"], spawn_x, veh_w):
            return None

        # Keep vertical position centered in lane, with room above for label
        spawn_y = float(lane["center_y"] - veh_h // 2)
        speed = self._rng.uniform(*spec["speed_range"])

        plate = None
        active_all = (
            self._active_plates_fn()
            if self._active_plates_fn is not None
            else {v.plate_number for v in self.vehicles}
        )
        if self._test_stolen_plates and self._rng.random() < 0.14:
            candidates = [
                p
                for p in self._test_stolen_plates
                if p not in active_all and self._plate_types.get(p, vtype) == vtype
            ]
            if candidates:
                plate = self._rng.choice(candidates)
        if plate is None and self._roaming_pool and x_override is None and self._rng.random() < 0.25:
            roam_candidates = [
                r_plate
                for r_plate, r_vtype in self._roaming_pool
                if r_vtype == vtype and r_plate not in active_all
            ]
            if roam_candidates:
                plate = self._rng.choice(roam_candidates)
        if plate is None:
            plate = self._plate_gen.generate()

        if plate not in self._plate_types:
            self._plate_types[plate] = vtype

        vehicle = Vehicle(
            vehicle_id=self._id_gen.next_id(),
            vehicle_type=vtype,
            plate_number=plate,
            x=spawn_x,
            y=spawn_y,
            speed=speed,
            direction=lane["direction"],
            lane_index=lane["index"],
            camera_id=self.camera_id,
            width=veh_w,
            height=veh_h,
            color=spec["color"],
        )
        self.vehicles.append(vehicle)
        return vehicle

    def step(self) -> None:
        """Advance vehicle positions, prune exited vehicles, and spawn new ones."""
        self.frame_count += 1
        for veh in self.vehicles:
            veh.move()

        remaining: list[Vehicle] = []
        for veh in self.vehicles:
            if veh.is_out_of_bounds(self.width):
                if self._roaming_pool is not None:
                    if not any(p == veh.plate_number for p, _ in self._roaming_pool):
                        self._roaming_pool.append((veh.plate_number, veh.vehicle_type))
                        if len(self._roaming_pool) > 30:
                            self._roaming_pool.pop(0)
            else:
                remaining.append(veh)
        self.vehicles = remaining

        profile = CONDITION_PROFILES[self.condition]
        _, max_target = profile["target_range"]
        if len(self.vehicles) < max_target and self._rng.random() < profile["spawn_prob"]:
            self._try_spawn_vehicle()

        self.latest_frame = self.render_frame()

    @staticmethod
    def _rect_overlap_area(
        a: tuple[int, int, int, int],
        b: tuple[int, int, int, int],
    ) -> int:
        """Return pixel intersection area between two (x1, y1, x2, y2) rectangles."""
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0
        return (ix2 - ix1) * (iy2 - iy1)

    def _compute_plate_rect(self, veh: Vehicle) -> tuple[int, int, int, int]:
        """Compute the white number plate rectangle below *veh*."""
        x1 = int(veh.x)
        y2 = int(veh.y) + veh.height
        plate_w = 104
        plate_h = 16
        px1 = max(2, min(self.width - plate_w - 2, x1 + (veh.width - plate_w) // 2))
        py1 = min(self.height - plate_h - 4, y2 + 3)
        return (px1, py1, px1 + plate_w, py1 + plate_h)

    def _draw_vehicle_body(self, frame: np.ndarray, veh: Vehicle) -> None:
        """Draw a stylized vehicle body, windshield, and wheels."""
        x1 = int(veh.x)
        y1 = int(veh.y)
        x2 = x1 + veh.width
        y2 = y1 + veh.height

        # Main vehicle body
        cv2.rectangle(frame, (x1, y1), (x2, y2), veh.color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (240, 240, 240), 1)

        # Windshield / cabin highlight oriented toward direction of travel
        cabin_margin = max(6, veh.width // 6)
        if veh.direction == 1:
            wx1, wx2 = x2 - cabin_margin - 10, x2 - 5
        else:
            wx1, wx2 = x1 + 5, x1 + cabin_margin + 10
        cv2.rectangle(frame, (wx1, y1 + 4), (wx2, y2 - 4), (45, 55, 65), -1)

        # Wheels
        wheel_y_top = y1 - 2
        wheel_y_bot = y2 - 2
        for wx in (x1 + 8, x2 - 14):
            cv2.rectangle(frame, (wx, wheel_y_top), (wx + 8, wheel_y_top + 4), (20, 20, 20), -1)
            cv2.rectangle(frame, (wx, wheel_y_bot), (wx + 8, wheel_y_bot + 4), (20, 20, 20), -1)

    def _draw_vehicle_plate(
        self,
        frame: np.ndarray,
        veh: Vehicle,
        plate_rect: tuple[int, int, int, int],
    ) -> None:
        """Draw the crisp white synthetic Indian-style plate badge below *veh*."""
        px1, py1, px2, py2 = plate_rect
        cv2.rectangle(frame, (px1, py1), (px2, py2), (245, 245, 245), -1)
        cv2.rectangle(frame, (px1, py1), (px2, py2), (30, 30, 30), 1)
        cv2.putText(
            frame,
            veh.plate_number,
            (px1 + 4, py1 + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (15, 15, 15),
            1,
            cv2.LINE_AA,
        )

    def _place_vehicle_label(
        self,
        veh: Vehicle,
        label_w: int,
        label_h: int,
        occupied: list[tuple[int, int, int, int]],
    ) -> tuple[int, int, int, int]:
        """Choose a readable, non-overlapping rectangle for the simulator vehicle label."""
        x1 = int(veh.x)
        y1 = int(veh.y)
        x2 = x1 + veh.width
        y2 = y1 + veh.height

        min_x, max_x = 2, self.width - 2
        min_y, max_y = self._hud_height + 2, self.height - 2

        candidates = [
            (x1, y1 - label_h - 3),
            (x2 - label_w, y1 - label_h - 3),
            (x1 + (veh.width - label_w) // 2, y1 - label_h - 3),
            (x2 + 4, y1 - label_h - 2),
            (x1 - label_w - 4, y1 - label_h - 2),
            (x1, y1 - 2 * label_h - 6),
            (x1, y2 + 22),
        ]

        best_rect: Optional[tuple[int, int, int, int]] = None
        best_score = float("inf")

        for cx, cy in candidates:
            rx1 = max(min_x, min(max_x - label_w, cx))
            ry1 = max(min_y, min(max_y - label_h, cy))
            rect = (rx1, ry1, rx1 + label_w, ry1 + label_h)
            overlap = sum(self._rect_overlap_area(rect, obs) for obs in occupied)
            if overlap == 0:
                return rect
            if overlap < best_score:
                best_score = overlap
                best_rect = rect

        assert best_rect is not None
        return best_rect

    def _draw_vehicle_label(
        self,
        frame: np.ndarray,
        veh: Vehicle,
        occupied: list[tuple[int, int, int, int]],
    ) -> None:
        """Draw a compact desaturated simulator ID pill above *veh* without overlapping."""
        spec_label = VEHICLE_SPECS[veh.vehicle_type]["label"]
        top_text = f"{veh.vehicle_id} [{spec_label}]"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.34
        (tw, th), _ = cv2.getTextSize(top_text, font, font_scale, 1)
        label_w = tw + 8
        label_h = th + 6

        rect = self._place_vehicle_label(veh, label_w, label_h, occupied)
        rx1, ry1, rx2, ry2 = rect
        occupied.append((rx1 - 2, ry1 - 2, rx2 + 2, ry2 + 2))

        # Low-saturation charcoal pill so VehicleDetector's HSV saturation mask ignores it.
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (28, 30, 34), -1)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (82, 85, 90), 1)
        cv2.putText(
            frame,
            top_text,
            (rx1 + 4, ry2 - 4),
            font,
            font_scale,
            (225, 228, 232),
            1,
            cv2.LINE_AA,
        )

    def render_frame(self) -> np.ndarray:
        """Render the current camera scene into a BGR OpenCV image."""
        frame = self._base_road.copy()

        # Pass 1: Draw all vehicle bodies and record body + plate obstacles.
        occupied: list[tuple[int, int, int, int]] = []
        plate_rects: list[tuple[int, int, int, int]] = []
        for veh in self.vehicles:
            self._draw_vehicle_body(frame, veh)
            x1, y1 = int(veh.x), int(veh.y)
            occupied.append((x1 - 2, y1 - 2, x1 + veh.width + 2, y1 + veh.height + 2))
            prect = self._compute_plate_rect(veh)
            plate_rects.append(prect)
            occupied.append((prect[0] - 2, prect[1] - 2, prect[2] + 2, prect[3] + 2))

        # Pass 2: Draw number plates so bodies never obscure plates.
        for veh, prect in zip(self.vehicles, plate_rects):
            self._draw_vehicle_plate(frame, veh, prect)

        # Pass 3: Draw simulator vehicle ID pills in collision-free slots.
        for veh in self.vehicles:
            self._draw_vehicle_label(frame, veh, occupied)

        # Top HUD bar text
        cam_title = f"{self.camera_id} | {self.name}"
        cv2.putText(
            frame,
            cam_title,
            (12, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cond_colors = {
            "LOW": (80, 210, 110),
            "MODERATE": (0, 195, 255),
            "HEAVY": (60, 75, 245),
        }
        cond_text = f"TRAFFIC: {self.condition} | VEHICLES: {len(self.vehicles)}"
        cv2.putText(
            frame,
            cond_text,
            (12, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            cond_colors[self.condition],
            1,
            cv2.LINE_AA,
        )

        # Clear synthetic simulation badge on top-right
        badge_x1, badge_y1 = self.width - 210, 10
        badge_x2, badge_y2 = self.width - 10, 36
        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (45, 95, 180), -1)
        cv2.rectangle(frame, (badge_x1, badge_y1), (badge_x2, badge_y2), (170, 210, 255), 1)
        cv2.putText(
            frame,
            "SYNTHETIC SIMULATION",
            (badge_x1 + 12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        return frame


class TrafficSimulator:
    """Coordinates all three simulated urban traffic cameras."""

    def __init__(
        self,
        seed: Optional[int] = None,
        test_stolen_plates: Optional[list[str]] = None,
        test_stolen_vehicles: Optional[dict[str, str]] = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._id_gen = VehicleIDGenerator()
        self._plate_gen = PlateGenerator(seed=seed)
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._roaming_pool: list[tuple[str, str]] = []
        self._plate_types: dict[str, str] = {}

        stolen_list = list(test_stolen_plates) if test_stolen_plates else []
        if test_stolen_vehicles:
            for raw_plate, raw_type in test_stolen_vehicles.items():
                norm = normalize_plate(raw_plate)
                if norm:
                    self._plate_types[norm] = raw_type.strip().lower()
                    if norm not in stolen_list:
                        stolen_list.append(norm)

        self.cameras: dict[str, CameraSimulation] = {}
        for cam_id, cam_cfg in config.CAMERAS.items():
            cam_seed = self._rng.randint(0, 1_000_000) if seed is not None else None
            cam_rng = random.Random(cam_seed)
            self.cameras[cam_id] = CameraSimulation(
                camera_id=cam_id,
                camera_cfg=cam_cfg,
                id_generator=self._id_gen,
                plate_generator=self._plate_gen,
                rng=cam_rng,
                condition=DEFAULT_CAMERA_CONDITIONS.get(cam_id, "MODERATE"),
                test_stolen_plates=stolen_list,
                roaming_pool=self._roaming_pool,
                active_plates_fn=self._all_active_plates,
                plate_types=self._plate_types,
            )

    def _all_active_plates(self) -> set[str]:
        active: set[str] = set()
        for cam in self.cameras.values():
            for veh in cam.vehicles:
                active.add(veh.plate_number)
        return active

    def get_plate_vehicle_type(self, plate_number: str) -> Optional[str]:
        """Return the simulator's ground-truth vehicle type for *plate_number*."""
        norm = normalize_plate(plate_number)
        with self._lock:
            return self._plate_types.get(norm)

    @property
    def is_running(self) -> bool:
        """Return True if the background simulation loop is active."""
        return self._running

    def start(self, interval_seconds: float = 1 / 15) -> None:
        """Start continuous background updates across all cameras."""
        if self._running:
            return
        self._running = True

        def _loop() -> None:
            while self._running:
                self.update(steps=1)
                time.sleep(interval_seconds)

        self._thread = threading.Thread(target=_loop, daemon=True, name="TrafficSimulator")
        self._thread.start()

    def stop(self) -> None:
        """Stop the background simulation loop."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def update(self, steps: int = 1) -> None:
        """Advance all cameras by *steps* simulation ticks."""
        with self._lock:
            for _ in range(steps):
                for cam in self.cameras.values():
                    cam.step()

    def set_traffic_condition(
        self,
        condition: str,
        camera_id: Optional[str] = None,
    ) -> None:
        """Change traffic condition for one camera or all cameras."""
        with self._lock:
            if camera_id is not None:
                self._validate_camera_id(camera_id)
                self.cameras[camera_id].set_condition(condition)
            else:
                for cam in self.cameras.values():
                    cam.set_condition(condition)

    def _validate_camera_id(self, camera_id: str) -> None:
        if camera_id not in self.cameras:
            raise KeyError(
                f"Unknown camera_id '{camera_id}'. Expected one of {list(self.cameras)}."
            )

    def get_camera_frame(self, camera_id: str) -> np.ndarray:
        """Return a copy of the latest OpenCV BGR frame for *camera_id*."""
        with self._lock:
            self._validate_camera_id(camera_id)
            return self.cameras[camera_id].latest_frame.copy()

    def get_camera_vehicles(self, camera_id: str) -> list[dict[str, Any]]:
        """Return active vehicle metadata dictionaries for *camera_id*."""
        with self._lock:
            self._validate_camera_id(camera_id)
            return [v.to_dict() for v in self.cameras[camera_id].vehicles]

    def get_camera_state(self, camera_id: str) -> dict[str, Any]:
        """Return frame and metadata snapshot for a single camera."""
        with self._lock:
            self._validate_camera_id(camera_id)
            cam = self.cameras[camera_id]
            return {
                "camera_id": cam.camera_id,
                "name": cam.name,
                "location": cam.location,
                "condition": cam.condition,
                "frame_count": cam.frame_count,
                "vehicle_count": len(cam.vehicles),
                "vehicles": [v.to_dict() for v in cam.vehicles],
                "frame": cam.latest_frame.copy(),
            }

    def get_all_states(self) -> dict[str, dict[str, Any]]:
        """Return state snapshots for all three cameras."""
        return {cam_id: self.get_camera_state(cam_id) for cam_id in self.cameras}
```

---
## `simulator/vehicles.py`

```python
"""Vehicle models and specifications for synthetic traffic simulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config

# Visual and kinematic specifications per vehicle category (BGR colors for OpenCV).
VEHICLE_SPECS: dict[str, dict[str, Any]] = {
    "car": {
        "size": (76, 36),
        "color": (215, 130, 45),  # Blue-steel
        "speed_range": (4.0, 7.5),
        "label": "CAR",
    },
    "bike": {
        "size": (44, 22),
        "color": (210, 195, 50),  # Cyan-teal
        "speed_range": (5.5, 9.0),
        "label": "BIKE",
    },
    "bus": {
        "size": (126, 44),
        "color": (55, 110, 235),  # Orange-red
        "speed_range": (2.5, 4.5),
        "label": "BUS",
    },
    "truck": {
        "size": (112, 42),
        "color": (165, 85, 145),  # Muted purple
        "speed_range": (2.5, 4.8),
        "label": "TRUCK",
    },
    "auto_rickshaw": {
        "size": (58, 30),
        "color": (45, 195, 225),  # Auto yellow-amber
        "speed_range": (3.5, 6.2),
        "label": "AUTO",
    },
}


class VehicleIDGenerator:
    """Generates strictly unique vehicle IDs across the simulation."""

    def __init__(self, prefix: str = "VEH", start: int = 1) -> None:
        self._prefix = prefix
        self._counter = start

    def next_id(self) -> str:
        """Return the next unique vehicle identifier."""
        vid = f"{self._prefix}-{self._counter:04d}"
        self._counter += 1
        return vid


@dataclass
class Vehicle:
    """Represents a simulated vehicle moving through a camera scene."""

    vehicle_id: str
    vehicle_type: str
    plate_number: str
    x: float
    y: float
    speed: float
    direction: int
    lane_index: int
    camera_id: str
    width: int
    height: int
    color: tuple[int, int, int]

    def __post_init__(self) -> None:
        if self.vehicle_type not in config.VEHICLE_CATEGORIES:
            raise ValueError(
                f"Unsupported vehicle_type '{self.vehicle_type}'. "
                f"Expected one of {config.VEHICLE_CATEGORIES}."
            )
        if self.direction not in (-1, 1):
            raise ValueError("direction must be 1 (left-to-right) or -1 (right-to-left).")

    def move(self, scale: float = 1.0) -> None:
        """Advance the vehicle's horizontal position."""
        self.x += self.speed * self.direction * scale

    def is_out_of_bounds(self, frame_width: int, margin: int = 20) -> bool:
        """Return True once the vehicle has completely exited the camera view."""
        if self.direction == 1:
            return self.x > frame_width + margin
        return (self.x + self.width) < -margin

    def to_dict(self) -> dict[str, Any]:
        """Serialize vehicle state into a JSON-friendly dictionary."""
        return {
            "vehicle_id": self.vehicle_id,
            "vehicle_type": self.vehicle_type,
            "plate_number": self.plate_number,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "width": self.width,
            "height": self.height,
            "speed": round(self.speed, 2),
            "direction": self.direction,
            "lane_index": self.lane_index,
            "camera_id": self.camera_id,
        }
```

---
## `static/css/style.css`

```css
/* CityVision AI – Smart City Traffic Command Center Stylesheet */

:root {
    --bg-base: #040812;
    --bg-navy: #081020;
    --bg-surface: rgba(12, 20, 38, 0.72);
    --bg-surface-solid: #0c1426;
    --bg-elevated: rgba(20, 33, 58, 0.8);
    --bg-inset: rgba(6, 11, 22, 0.86);

    --border-subtle: rgba(148, 163, 184, 0.14);
    --border-highlight: rgba(255, 255, 255, 0.06);
    --border-glow-cyan: rgba(34, 211, 238, 0.42);
    --border-glow-blue: rgba(59, 130, 246, 0.42);
    --border-glow-purple: rgba(168, 85, 247, 0.42);
    --border-glow-green: rgba(16, 185, 129, 0.42);
    --border-glow-red: rgba(239, 68, 68, 0.55);

    --text-main: #f1f5f9;
    --text-secondary: #cbd5e1;
    --text-muted: #8ea0bb;

    --cyan: #22d3ee;
    --blue: #3b82f6;
    --purple: #a855f7;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;

    --sidebar-width: 268px;
    --sidebar-collapsed-width: 82px;
    --topbar-height: 72px;
    --radius-lg: 15px;
    --radius-md: 11px;
    --radius-sm: 7px;

    --shadow-card: 0 14px 36px rgba(2, 6, 17, 0.5), inset 0 1px 0 var(--border-highlight);
    --font-sans: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    --font-mono: "JetBrains Mono", "Cascadia Mono", "Consolas", monospace;
}

*,
*::before,
*::after {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

html {
    scroll-behavior: smooth;
    color-scheme: dark;
}

body {
    font-family: var(--font-sans);
    background-color: var(--bg-base);
    background-image:
        radial-gradient(circle at 12% 8%, rgba(34, 211, 238, 0.1), transparent 36%),
        radial-gradient(circle at 88% 12%, rgba(168, 85, 247, 0.08), transparent 38%),
        radial-gradient(circle at 50% 88%, rgba(59, 130, 246, 0.08), transparent 46%);
    background-attachment: fixed;
    color: var(--text-main);
    line-height: 1.5;
    min-height: 100vh;
    overflow-x: hidden;
    -webkit-font-smoothing: antialiased;
}

/* Subtle Architectural Command Grid */
.command-backdrop-grid {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        linear-gradient(to right, rgba(148, 163, 184, 0.04) 1px, transparent 1px),
        linear-gradient(to bottom, rgba(148, 163, 184, 0.04) 1px, transparent 1px);
    background-size: 48px 48px;
    mask-image: radial-gradient(ellipse at 50% 25%, rgba(0, 0, 0, 0.75), transparent 80%);
    -webkit-mask-image: radial-gradient(ellipse at 50% 25%, rgba(0, 0, 0, 0.75), transparent 80%);
}

.hidden {
    display: none !important;
}

.sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    border: 0;
}

:focus-visible {
    outline: 2px solid var(--cyan);
    outline-offset: 2px;
}

/* App Shell & Collapsible Sidebar */
.app-shell {
    position: relative;
    z-index: 1;
    display: flex;
    min-height: 100vh;
}

.sidebar {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: var(--sidebar-width);
    background: linear-gradient(180deg, rgba(8, 15, 30, 0.96), rgba(5, 10, 20, 0.98));
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-right: 1px solid var(--border-subtle);
    box-shadow: 8px 0 32px rgba(2, 6, 17, 0.45);
    display: flex;
    flex-direction: column;
    z-index: 40;
    transition: width 0.25s cubic-bezier(0.4, 0, 0.2, 1), transform 0.25s cubic-bezier(0.4, 0, 0.2, 1);
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 1rem 1rem;
    min-height: var(--topbar-height);
    border-bottom: 1px solid var(--border-subtle);
}

.brand-logo {
    width: 38px;
    height: 38px;
    flex-shrink: 0;
    filter: drop-shadow(0 0 10px rgba(34, 211, 238, 0.22));
}

.brand-logo svg {
    width: 100%;
    height: 100%;
    display: block;
}

.brand-text {
    display: flex;
    flex-direction: column;
    min-width: 0;
    flex: 1;
}

.brand-name {
    font-size: 1rem;
    font-weight: 800;
    letter-spacing: -0.015em;
    color: var(--text-main);
    white-space: nowrap;
}

.brand-tag {
    font-size: 0.67rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--cyan);
    white-space: nowrap;
}

.sidebar-toggle-btn {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    border: 1px solid var(--border-subtle);
    background: rgba(255, 255, 255, 0.03);
    color: var(--text-muted);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    flex-shrink: 0;
    transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease, transform 0.25s ease;
}

.sidebar-toggle-btn:hover {
    background: rgba(34, 211, 238, 0.14);
    border-color: var(--border-glow-cyan);
    color: var(--cyan);
}

.sidebar-toggle-btn svg {
    width: 15px;
    height: 15px;
}

.sidebar-nav-section-label {
    padding: 0.95rem 1.1rem 0.35rem;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: rgba(142, 160, 187, 0.72);
    text-transform: uppercase;
}

.sidebar-nav {
    flex: 1;
    padding: 0.35rem 0.75rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.32rem;
    overflow-y: auto;
}

.nav-item {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    padding: 0.72rem 0.85rem;
    border-radius: 10px;
    color: var(--text-muted);
    text-decoration: none;
    font-size: 0.86rem;
    font-weight: 500;
    border: 1px solid transparent;
    transition: background 0.18s ease, color 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
    position: relative;
}

.nav-item:hover {
    background: rgba(59, 130, 246, 0.1);
    color: var(--text-main);
    border-color: rgba(59, 130, 246, 0.22);
}

.nav-item.active {
    background: linear-gradient(90deg, rgba(34, 211, 238, 0.16), rgba(59, 130, 246, 0.08));
    color: #ffffff;
    border-color: rgba(34, 211, 238, 0.38);
    box-shadow: 0 4px 18px rgba(34, 211, 238, 0.1);
}

.nav-item.active::before {
    content: "";
    position: absolute;
    left: -0.75rem;
    top: 20%;
    bottom: 20%;
    width: 3px;
    border-radius: 0 3px 3px 0;
    background: var(--cyan);
    box-shadow: 0 0 12px var(--cyan);
}

.nav-icon {
    width: 20px;
    height: 20px;
    flex-shrink: 0;
    display: inline-flex;
    align-items: center;
    justify-content: center;
}

.nav-icon svg {
    width: 19px;
    height: 19px;
}

.nav-item.active .nav-icon {
    color: var(--cyan);
}

.nav-label {
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    flex: 1;
}

.nav-badge {
    background: rgba(239, 68, 68, 0.22);
    color: #fecaca;
    border: 1px solid rgba(239, 68, 68, 0.58);
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 0.08rem 0.46rem;
    font-variant-numeric: tabular-nums;
}

.sidebar-footer {
    padding: 0.85rem;
    border-top: 1px solid var(--border-subtle);
}

.sidebar-sim-card {
    background: linear-gradient(135deg, rgba(34, 211, 238, 0.08), rgba(59, 130, 246, 0.05));
    border: 1px solid rgba(34, 211, 238, 0.22);
    border-radius: 10px;
    padding: 0.72rem 0.82rem;
}

.sim-indicator-row {
    display: flex;
    align-items: center;
    gap: 0.45rem;
}

.sim-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: var(--cyan);
}

.sim-note {
    font-size: 0.71rem;
    color: var(--text-muted);
    margin-top: 0.35rem;
    line-height: 1.38;
}

/* Collapsed Desktop Sidebar (clean stacked header, zero overflow) */
.app-shell.sidebar-collapsed .sidebar {
    width: var(--sidebar-collapsed-width);
}

.app-shell.sidebar-collapsed .brand-text,
.app-shell.sidebar-collapsed .sidebar-nav-section-label,
.app-shell.sidebar-collapsed .nav-label,
.app-shell.sidebar-collapsed .nav-badge,
.app-shell.sidebar-collapsed .sidebar-footer {
    display: none;
}

.app-shell.sidebar-collapsed .sidebar-brand {
    flex-direction: column;
    justify-content: center;
    padding: 0.85rem 0.5rem;
    gap: 0.55rem;
}

.app-shell.sidebar-collapsed .sidebar-toggle-btn {
    transform: rotate(180deg);
    width: 32px;
    height: 24px;
}

.app-shell.sidebar-collapsed .nav-item {
    justify-content: center;
    padding: 0.78rem;
}

.app-shell.sidebar-collapsed .workspace {
    margin-left: var(--sidebar-collapsed-width);
}

/* Workspace & Top Command Bar */
.workspace {
    flex: 1;
    margin-left: var(--sidebar-width);
    min-width: 0;
    display: flex;
    flex-direction: column;
    transition: margin-left 0.25s cubic-bezier(0.4, 0, 0.2, 1);
}

.topbar {
    position: sticky;
    top: 0;
    z-index: 30;
    min-height: var(--topbar-height);
    padding: 0.72rem 1.75rem;
    background: rgba(6, 11, 23, 0.84);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-bottom: 1px solid var(--border-subtle);
    box-shadow: 0 8px 24px rgba(2, 6, 17, 0.38);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
}

.topbar::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: -1px;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(34, 211, 238, 0.35), rgba(168, 85, 247, 0.28), transparent);
    pointer-events: none;
}

.topbar-left {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    min-width: 0;
}

.mobile-menu-btn {
    display: none;
    width: 38px;
    height: 38px;
    border-radius: 9px;
    border: 1px solid var(--border-subtle);
    background: rgba(255, 255, 255, 0.04);
    color: var(--text-main);
    align-items: center;
    justify-content: center;
    cursor: pointer;
}

.mobile-menu-btn svg {
    width: 19px;
    height: 19px;
}

.topbar-title-wrap {
    display: flex;
    flex-direction: column;
    min-width: 0;
}

.topbar-eyebrow {
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    color: var(--cyan);
}

.topbar-title {
    font-size: 1.05rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    color: var(--text-main);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.topbar-right {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    flex-wrap: wrap;
}

.live-monitoring-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.13);
    border: 1px solid rgba(16, 185, 129, 0.38);
    color: #6ee7b7;
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.07em;
}

.live-monitoring-pill.is-delayed {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.42);
    color: #fcd34d;
}

.topbar-clock {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    padding: 0.26rem 0.74rem;
    border-radius: 9px;
    background: rgba(12, 20, 38, 0.78);
    border: 1px solid var(--border-subtle);
    font-variant-numeric: tabular-nums;
    line-height: 1.2;
}

.clock-date {
    font-size: 0.65rem;
    color: var(--text-muted);
    font-weight: 500;
}

.clock-time {
    font-family: var(--font-mono);
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--text-main);
}

.operator-pill {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.25rem 0.7rem 0.25rem 0.34rem;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid var(--border-subtle);
}

.operator-avatar {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background: linear-gradient(135deg, rgba(34, 211, 238, 0.26), rgba(168, 85, 247, 0.26));
    border: 1px solid rgba(34, 211, 238, 0.48);
    color: var(--cyan);
    display: flex;
    align-items: center;
    justify-content: center;
}

.operator-avatar svg {
    width: 15px;
    height: 15px;
}

.operator-meta {
    display: flex;
    flex-direction: column;
    line-height: 1.15;
}

.operator-name {
    font-size: 0.73rem;
    font-weight: 600;
    color: var(--text-main);
}

.operator-role {
    font-size: 0.63rem;
    color: var(--text-muted);
}

/* Pulse Dots & Badges */
.pulse-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

.pulse-green {
    background: var(--green);
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7);
    animation: pulseRingGreen 2s infinite;
}

.pulse-cyan {
    background: var(--cyan);
    box-shadow: 0 0 0 0 rgba(34, 211, 238, 0.7);
    animation: pulseRingCyan 2.2s infinite;
}

@keyframes pulseRingGreen {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65); }
    70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

@keyframes pulseRingCyan {
    0% { box-shadow: 0 0 0 0 rgba(34, 211, 238, 0.65); }
    70% { box-shadow: 0 0 0 7px rgba(34, 211, 238, 0); }
    100% { box-shadow: 0 0 0 0 rgba(34, 211, 238, 0); }
}

.badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.28rem 0.68rem;
    border-radius: 999px;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    white-space: nowrap;
}

.badge-sim {
    background: rgba(59, 130, 246, 0.16);
    color: #93c5fd;
    border: 1px solid rgba(59, 130, 246, 0.4);
}

.badge-cyan {
    background: rgba(34, 211, 238, 0.14);
    color: #67e8f9;
    border: 1px solid rgba(34, 211, 238, 0.4);
}

.badge-purple {
    background: rgba(168, 85, 247, 0.16);
    color: #d8b4fe;
    border: 1px solid rgba(168, 85, 247, 0.42);
}

.badge-live {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.44);
}

.badge-offline {
    background: rgba(239, 68, 68, 0.18);
    color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.48);
}

.badge-warn {
    background: rgba(245, 158, 11, 0.16);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.42);
}

.badge-history {
    background: rgba(16, 185, 129, 0.14);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.4);
}

/* Main Container & Sections */
.container {
    width: 100%;
    max-width: 1540px;
    margin: 0 auto;
    padding: 1.5rem 1.75rem 3rem;
    display: flex;
    flex-direction: column;
    gap: 1.9rem;
}

.command-section {
    display: flex;
    flex-direction: column;
    gap: 1rem;
    scroll-margin-top: calc(var(--topbar-height) + 1rem);
}

.overview-section,
.vehicle-search-section {
    scroll-margin-top: calc(var(--topbar-height) + 1rem);
}

.section-heading {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    flex-wrap: wrap;
}

.section-heading h3 {
    font-size: 1.18rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--text-main);
}

.section-heading p {
    font-size: 0.84rem;
    color: var(--text-muted);
    margin-top: 0.15rem;
}

/* Glass Panels */
.glass-panel,
.panel {
    background: var(--bg-surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-card);
}

.panel {
    padding: 1.2rem 1.3rem;
    display: flex;
    flex-direction: column;
    gap: 0.95rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

/* Overview Header */
.overview-section {
    display: flex;
    flex-direction: column;
    gap: 1.15rem;
}

.overview-header {
    position: relative;
    overflow: hidden;
    padding: 1.4rem 1.6rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1.35rem;
    flex-wrap: wrap;
    background:
        radial-gradient(circle at 8% 20%, rgba(34, 211, 238, 0.12), transparent 45%),
        radial-gradient(circle at 92% 80%, rgba(168, 85, 247, 0.1), transparent 45%),
        linear-gradient(135deg, rgba(13, 24, 46, 0.9), rgba(8, 14, 28, 0.86));
    border: 1px solid rgba(34, 211, 238, 0.25);
}

.overview-badges {
    display: flex;
    gap: 0.48rem;
    flex-wrap: wrap;
    margin-bottom: 0.6rem;
}

.overview-copy h2 {
    font-size: 1.56rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    background: linear-gradient(92deg, #f8fafc 0%, #93c5fd 55%, #22d3ee 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.overview-copy p {
    font-size: 0.91rem;
    color: var(--text-secondary);
    margin-top: 0.28rem;
}

.overview-controls {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.5rem;
    background: rgba(6, 11, 22, 0.72);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 0.85rem 1.05rem;
}

.overview-ctrl-head {
    width: 100%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
}

.overview-ctrl-label {
    font-size: 0.71rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
}

.ctrl-hint {
    font-family: var(--font-mono);
    font-size: 0.66rem;
    color: var(--cyan);
}

.ctrl-feedback {
    font-size: 0.73rem;
    color: var(--text-muted);
}

/* KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1rem;
}

.kpi-card {
    position: relative;
    background: var(--bg-surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 1.15rem 1.25rem;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    box-shadow: var(--shadow-card);
    overflow: hidden;
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    opacity: 0.95;
}

.kpi-card::after {
    content: "";
    position: absolute;
    top: -40px;
    right: -40px;
    width: 110px;
    height: 110px;
    border-radius: 50%;
    opacity: 0.14;
    pointer-events: none;
}

.kpi-card.kpi-cyan::before { background: linear-gradient(90deg, var(--cyan), var(--blue)); }
.kpi-card.kpi-cyan::after { background: radial-gradient(circle, var(--cyan), transparent 70%); }
.kpi-card.kpi-purple::before { background: linear-gradient(90deg, var(--purple), var(--blue)); }
.kpi-card.kpi-purple::after { background: radial-gradient(circle, var(--purple), transparent 70%); }
.kpi-card.kpi-green::before { background: linear-gradient(90deg, var(--green), var(--cyan)); }
.kpi-card.kpi-green::after { background: radial-gradient(circle, var(--green), transparent 70%); }
.kpi-card.kpi-red::before { background: linear-gradient(90deg, var(--red), var(--amber)); }
.kpi-card.kpi-red::after { background: radial-gradient(circle, var(--red), transparent 70%); }

.kpi-card:hover {
    transform: translateY(-2px);
}

.kpi-card.kpi-cyan:hover { border-color: var(--border-glow-cyan); box-shadow: 0 16px 36px rgba(34, 211, 238, 0.1); }
.kpi-card.kpi-purple:hover { border-color: var(--border-glow-purple); box-shadow: 0 16px 36px rgba(168, 85, 247, 0.1); }
.kpi-card.kpi-green:hover { border-color: var(--border-glow-green); box-shadow: 0 16px 36px rgba(16, 185, 129, 0.1); }
.kpi-card.kpi-red:hover { border-color: var(--border-glow-red); box-shadow: 0 16px 36px rgba(239, 68, 68, 0.12); }

.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}

.kpi-label {
    font-size: 0.74rem;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.07em;
}

.kpi-icon {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.kpi-icon svg {
    width: 18px;
    height: 18px;
}

.kpi-icon-cyan { background: rgba(34, 211, 238, 0.14); color: var(--cyan); border: 1px solid rgba(34, 211, 238, 0.34); }
.kpi-icon-purple { background: rgba(168, 85, 247, 0.15); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.34); }
.kpi-icon-green { background: rgba(16, 185, 129, 0.14); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.34); }
.kpi-icon-red { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.38); }

.kpi-value {
    font-size: 2.05rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    font-variant-numeric: tabular-nums;
    line-height: 1.12;
    color: var(--text-main);
}

.alert-accent {
    color: #fca5a5;
}

.kpi-meta {
    font-size: 0.75rem;
    color: var(--text-muted);
}

/* Live Camera Monitoring Grid */
.camera-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.15rem;
}

.camera-card {
    background: var(--bg-surface);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(59, 130, 246, 0.28);
    border-radius: var(--radius-lg);
    overflow: hidden;
    display: flex;
    flex-direction: column;
    box-shadow: var(--shadow-card);
    transition: border-color 0.2s ease, box-shadow 0.2s ease, transform 0.2s ease;
}

.camera-card:hover {
    border-color: var(--border-glow-cyan);
    box-shadow: 0 18px 40px rgba(2, 6, 17, 0.6), 0 0 0 1px rgba(34, 211, 238, 0.2);
}

.camera-card.has-alert {
    border-color: rgba(239, 68, 68, 0.85);
    box-shadow: 0 0 0 1px rgba(239, 68, 68, 0.42), 0 14px 32px rgba(239, 68, 68, 0.2);
}

.camera-card:fullscreen,
.camera-card.is-theater {
    background: #040812;
    padding: 0.85rem;
    border-radius: 0;
}

.camera-card.is-theater {
    position: fixed;
    inset: 0;
    z-index: 120;
    border: 1px solid var(--border-glow-cyan);
}

.camera-card:fullscreen .video-wrapper,
.camera-card.is-theater .video-wrapper {
    flex: 1;
    aspect-ratio: auto;
    max-height: calc(100vh - 185px);
}

.camera-header {
    padding: 0.88rem 1rem;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.6rem;
    border-bottom: 1px solid var(--border-subtle);
    background: rgba(8, 14, 28, 0.76);
}

.camera-title-block {
    min-width: 0;
}

.camera-id-row {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    margin-bottom: 0.18rem;
}

.cam-code {
    font-family: var(--font-mono);
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--cyan);
    letter-spacing: 0.05em;
}

.live-feed-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: #6ee7b7;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.38);
    padding: 0.08rem 0.44rem;
    border-radius: 999px;
}

.live-feed-pill .pulse-dot {
    width: 6px;
    height: 6px;
}

.camera-header h4 {
    font-size: 0.97rem;
    font-weight: 700;
    color: var(--text-main);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.camera-loc {
    display: block;
    font-size: 0.74rem;
    color: var(--text-muted);
}

.camera-header-badges {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    flex-shrink: 0;
}

.cam-alert-badge {
    padding: 0.22rem 0.55rem;
    border-radius: 6px;
    font-size: 0.66rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    background: rgba(239, 68, 68, 0.26);
    color: #fecaca;
    border: 1px solid rgba(239, 68, 68, 0.72);
    animation: alertPulse 1.8s infinite;
}

.btn-icon {
    width: 28px;
    height: 28px;
    border-radius: 7px;
    border: 1px solid var(--border-subtle);
    background: rgba(255, 255, 255, 0.04);
    color: var(--text-secondary);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}

.btn-icon:hover {
    background: rgba(34, 211, 238, 0.16);
    border-color: var(--border-glow-cyan);
    color: var(--cyan);
}

.btn-icon svg {
    width: 14px;
    height: 14px;
}

.density-pill {
    padding: 0.22rem 0.58rem;
    border-radius: 6px;
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.density-low {
    background: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.44);
}

.density-moderate {
    background: rgba(245, 158, 11, 0.18);
    color: #fbbf24;
    border: 1px solid rgba(245, 158, 11, 0.48);
}

.density-heavy {
    background: rgba(239, 68, 68, 0.2);
    color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.56);
}

.video-wrapper {
    position: relative;
    background: #02050b;
    aspect-ratio: 16 / 9;
    width: 100%;
    overflow: hidden;
    border-bottom: 1px solid var(--border-subtle);
}

.video-wrapper img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    position: relative;
    z-index: 1;
}

.video-skeleton {
    position: absolute;
    inset: 0;
    z-index: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.55rem;
    font-size: 0.76rem;
    color: var(--text-muted);
    background:
        linear-gradient(110deg, rgba(12, 20, 38, 0.9) 25%, rgba(23, 36, 61, 0.9) 50%, rgba(12, 20, 38, 0.9) 75%);
    background-size: 200% 100%;
    animation: shimmerSlide 2s infinite linear;
}

.video-wrapper.is-loaded .video-skeleton {
    display: none;
}

@keyframes shimmerSlide {
    0% { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}

/* HUD Reticle Corners */
.hud-reticle {
    position: absolute;
    inset: 6px;
    z-index: 2;
    pointer-events: none;
}

.hud-corner {
    position: absolute;
    width: 11px;
    height: 11px;
    border-color: rgba(34, 211, 238, 0.42);
    border-style: solid;
}

.hud-tl { top: 0; left: 0; border-width: 1.5px 0 0 1.5px; border-radius: 3px 0 0 0; }
.hud-tr { top: 0; right: 0; border-width: 1.5px 1.5px 0 0; border-radius: 0 3px 0 0; }
.hud-bl { bottom: 0; left: 0; border-width: 0 0 1.5px 1.5px; border-radius: 0 0 0 3px; }
.hud-br { bottom: 0; right: 0; border-width: 0 1.5px 1.5px 0; border-radius: 0 0 3px 0; }

.video-overlay-top,
.video-overlay-bottom {
    position: absolute;
    left: 10px;
    right: 10px;
    z-index: 3;
    display: flex;
    justify-content: space-between;
    pointer-events: none;
}

.video-overlay-top {
    top: 10px;
}

.video-overlay-bottom {
    bottom: 10px;
}

.overlay-chip {
    background: rgba(4, 8, 18, 0.78);
    backdrop-filter: blur(6px);
    color: var(--text-secondary);
    border: 1px solid rgba(148, 163, 184, 0.22);
    font-family: var(--font-mono);
    font-size: 0.62rem;
    font-weight: 600;
    padding: 0.14rem 0.46rem;
    border-radius: 5px;
}

.overlay-chip-live {
    color: #fca5a5;
    border-color: rgba(239, 68, 68, 0.45);
}

.overlay-chip-subtle {
    color: #93c5fd;
    border-color: rgba(34, 211, 238, 0.22);
    font-size: 0.59rem;
}

.camera-metrics {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.5rem;
    padding: 0.8rem 1rem;
    border-bottom: 1px solid var(--border-subtle);
    background: rgba(12, 20, 38, 0.9);
}

.metric-item {
    display: flex;
    flex-direction: column;
    gap: 0.12rem;
}

.metric-item span {
    font-size: 0.66rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

.metric-item strong {
    font-family: var(--font-mono);
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-main);
    font-variant-numeric: tabular-nums;
}

.camera-controls {
    padding: 0.74rem 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
    background: rgba(6, 11, 22, 0.58);
}

.ctrl-label {
    font-size: 0.74rem;
    color: var(--text-muted);
}

.ctrl-label strong {
    color: var(--cyan);
}

.control-group {
    display: flex;
    gap: 0.35rem;
    flex-wrap: wrap;
}

.btn-cond {
    background: rgba(24, 38, 64, 0.88);
    color: var(--text-secondary);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 7px;
    padding: 0.38rem 0.75rem;
    font-size: 0.72rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
}

.btn-cond:hover {
    background: rgba(59, 130, 246, 0.22);
    border-color: var(--blue);
    color: #ffffff;
}

.btn-cond.btn-sm {
    padding: 0.26rem 0.54rem;
    font-size: 0.68rem;
}

.btn-cond.active {
    background: linear-gradient(135deg, var(--blue), #2563eb);
    border-color: var(--cyan);
    color: #ffffff;
    box-shadow: 0 0 12px rgba(59, 130, 246, 0.38);
}

.btn-cond.active[data-condition="LOW"] {
    background: linear-gradient(135deg, #059669, #10b981);
    border-color: #6ee7b7;
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.32);
}

.btn-cond.active[data-condition="MODERATE"] {
    background: linear-gradient(135deg, #d97706, #f59e0b);
    border-color: #fde68a;
    color: #090d16;
    box-shadow: 0 0 12px rgba(245, 158, 11, 0.32);
}

.btn-cond.active[data-condition="HEAVY"] {
    background: linear-gradient(135deg, #dc2626, #ef4444);
    border-color: #fca5a5;
    box-shadow: 0 0 12px rgba(239, 68, 68, 0.35);
}

/* Analytics Section */
.charts-grid,
.analytics-subgrid,
.alerts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1.15rem;
}

.analytics-panel {
    border-color: rgba(168, 85, 247, 0.25);
}

.analytics-panel:hover {
    border-color: rgba(168, 85, 247, 0.42);
}

.panel-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.65rem;
}

.panel-header-wrap {
    flex-wrap: wrap;
    row-gap: 0.65rem;
}

.panel-title-group {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
}

.panel-header h3,
.panel-header h4 {
    font-size: 1.01rem;
    font-weight: 700;
    color: var(--text-main);
}

.panel-note {
    display: block;
    font-size: 0.77rem;
    color: var(--text-muted);
}

.chart-box {
    position: relative;
    height: 280px;
    width: 100%;
}

.chart-box-doughnut {
    position: relative;
}

.doughnut-center {
    position: absolute;
    top: 50%;
    left: calc(50% - 76px);
    transform: translate(-50%, -50%);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    pointer-events: none;
    text-align: center;
}

.doughnut-center strong {
    font-family: var(--font-mono);
    font-size: 1.55rem;
    font-weight: 800;
    line-height: 1.05;
    color: var(--text-main);
}

.doughnut-center span {
    font-size: 0.61rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    color: var(--cyan);
}

/* Congestion Bars */
.congestion-bars {
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
}

.congestion-row {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
    padding: 0.78rem 0.9rem;
    border-radius: var(--radius-md);
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
}

.congestion-row-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.congestion-cam-label {
    font-size: 0.82rem;
    color: var(--text-secondary);
}

.congestion-cam-label strong {
    color: var(--cyan);
    font-family: var(--font-mono);
}

.congestion-stats {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.76rem;
    color: var(--text-muted);
    font-variant-numeric: tabular-nums;
}

.progress-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.14);
    overflow: hidden;
}

.progress-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.4s ease, background 0.3s ease;
}

.progress-low { background: linear-gradient(90deg, #10b981, #22d3ee); }
.progress-moderate { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
.progress-heavy { background: linear-gradient(90deg, #ef4444, #f97316); }

/* Vehicle Count Statistics Grid */
.vehicle-stats-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
}

.vstat-tile {
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 0.88rem 0.95rem;
    display: flex;
    flex-direction: column;
    gap: 0.28rem;
    transition: border-color 0.18s ease, transform 0.18s ease;
}

.vstat-tile:hover {
    border-color: var(--border-glow-purple);
    transform: translateY(-1px);
}

.vstat-tile-total {
    border-color: rgba(34, 211, 238, 0.35);
    background: linear-gradient(135deg, rgba(34, 211, 238, 0.1), rgba(168, 85, 247, 0.09));
}

.vstat-label {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.71rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.vstat-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

.dot-cyan { background: #22d3ee; }
.dot-blue { background: #3b82f6; }
.dot-purple { background: #a855f7; }
.dot-amber { background: #f59e0b; }
.dot-green { background: #10b981; }

.vstat-val {
    font-family: var(--font-mono);
    font-size: 1.48rem;
    font-weight: 700;
    color: var(--text-main);
    font-variant-numeric: tabular-nums;
}

/* Stolen Vehicle Alert Cards & ANPR */
.alert-panel {
    border-color: rgba(239, 68, 68, 0.36);
}

.alert-toolbar {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    flex-wrap: wrap;
}

.filter-bar {
    display: inline-flex;
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 3px;
    gap: 2px;
}

.filter-btn {
    background: transparent;
    color: var(--text-muted);
    border: none;
    border-radius: 6px;
    padding: 0.24rem 0.6rem;
    font-size: 0.72rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s ease, color 0.15s ease;
}

.filter-btn:hover {
    color: var(--text-main);
    background: rgba(59, 130, 246, 0.15);
}

.filter-btn.active {
    background: var(--blue);
    color: #ffffff;
}

.alert-banner {
    background: linear-gradient(90deg, rgba(239, 68, 68, 0.24), rgba(239, 68, 68, 0.08));
    border: 1px solid rgba(239, 68, 68, 0.58);
    border-left: 4px solid var(--red);
    color: #fee2e2;
    padding: 0.72rem 0.95rem;
    border-radius: 9px;
    font-size: 0.83rem;
    font-weight: 600;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
    flex-wrap: wrap;
    animation: alertPulse 2.4s infinite;
}

@keyframes alertPulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.22); }
    50% { box-shadow: 0 0 20px 0 rgba(239, 68, 68, 0.36); }
}

.alerts-cards-list {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
    max-height: 340px;
    overflow-y: auto;
    padding-right: 0.2rem;
}

.stolen-alert-card {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.34), rgba(22, 12, 24, 0.88));
    border: 1px solid rgba(239, 68, 68, 0.5);
    border-left: 4px solid var(--red);
    border-radius: 10px;
    padding: 0.8rem 0.98rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
    transition: transform 0.15s ease, border-color 0.15s ease;
}

.stolen-alert-card:hover {
    transform: translateX(2px);
    border-color: rgba(248, 113, 113, 0.82);
}

.stolen-alert-card.is-latest {
    box-shadow: 0 0 20px rgba(239, 68, 68, 0.24);
    animation: alertPulse 2.8s infinite;
}

.alert-card-left {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    flex-wrap: wrap;
}

.alert-card-id {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    color: #fca5a5;
    font-weight: 700;
}

.alert-card-right {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}

.anpr-legend {
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* OCR Confidence Bar */
.confidence-cell {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    color: #6ee7b7;
}

.confidence-track {
    width: 48px;
    height: 6px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.18);
    overflow: hidden;
}

.confidence-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #10b981, #22d3ee);
}

.confidence-na {
    font-family: var(--font-mono);
    font-size: 0.73rem;
    color: var(--text-muted);
}

/* Tables */
.table-wrap {
    overflow-x: auto;
    max-height: 340px;
    overflow-y: auto;
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    background: var(--bg-inset);
}

.table-wrap-alerts {
    max-height: 375px;
}

.table-wrap-history {
    max-height: 370px;
}

table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
}

.data-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background: #101b30;
    color: #9eb1cd;
    font-weight: 700;
    font-size: 0.69rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.7rem 0.82rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.22);
    text-align: left;
    white-space: nowrap;
}

.data-table td {
    padding: 0.62rem 0.82rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.1);
    vertical-align: middle;
}

.data-table tbody tr:nth-child(even) {
    background: rgba(255, 255, 255, 0.015);
}

.data-table tbody tr:hover {
    background: rgba(34, 211, 238, 0.07);
}

.data-table tbody tr.sighting-row-latest {
    background: rgba(16, 185, 129, 0.13);
    box-shadow: inset 3px 0 0 var(--green);
}

.data-table tbody tr:last-child td {
    border-bottom: none;
}

.id-cell,
.mono-cell {
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    color: var(--text-secondary);
    font-size: 0.78rem;
}

.plate-chip {
    display: inline-block;
    font-family: var(--font-mono);
    font-size: 0.79rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    padding: 0.2rem 0.56rem;
    border-radius: 6px;
    background: #162238;
    color: #f8fafc;
    border: 1px solid rgba(148, 163, 184, 0.34);
    white-space: nowrap;
}

.plate-chip-stolen {
    background: rgba(127, 29, 29, 0.6);
    color: #fecaca;
    border-color: rgba(248, 113, 113, 0.68);
}

.plate-chip-lg {
    font-size: 1.05rem;
    padding: 0.3rem 0.78rem;
}

.plate-chip-clickable {
    cursor: pointer;
    transition: border-color 0.15s ease, transform 0.12s ease, box-shadow 0.15s ease;
}

.plate-chip-clickable:hover {
    border-color: var(--cyan);
    box-shadow: 0 0 12px rgba(34, 211, 238, 0.28);
    transform: translateY(-1px);
}

.cam-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.18rem 0.56rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 700;
    white-space: nowrap;
}

.cam-pill-1 {
    background: rgba(34, 211, 238, 0.15);
    color: #67e8f9;
    border: 1px solid rgba(34, 211, 238, 0.42);
}

.cam-pill-2 {
    background: rgba(168, 85, 247, 0.16);
    color: #d8b4fe;
    border: 1px solid rgba(168, 85, 247, 0.42);
}

.cam-pill-3 {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.42);
}

.ts-cell {
    display: flex;
    flex-direction: column;
    line-height: 1.25;
    font-variant-numeric: tabular-nums;
}

.ts-main {
    color: var(--text-main);
    font-weight: 600;
    font-size: 0.79rem;
}

.ts-sub {
    color: var(--text-muted);
    font-size: 0.69rem;
}

.empty-cell {
    text-align: center;
    color: var(--text-muted);
    padding: 1.6rem;
}

.tag {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.18rem 0.52rem;
    border-radius: 5px;
    font-size: 0.68rem;
    font-weight: 700;
    white-space: nowrap;
}

.tag-ocr {
    background: rgba(16, 185, 129, 0.16);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.38);
}

.tag-fallback {
    background: rgba(245, 158, 11, 0.16);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.38);
}

.tag-stolen {
    background: rgba(239, 68, 68, 0.22);
    color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.45);
}

.tag-normal {
    background: rgba(59, 130, 246, 0.16);
    color: #93c5fd;
    border: 1px solid rgba(59, 130, 246, 0.36);
}

.tag-missing {
    background: rgba(245, 158, 11, 0.22);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.5);
}

.tag-latest {
    background: rgba(16, 185, 129, 0.22);
    color: #6ee7b7;
    border: 1px solid rgba(16, 185, 129, 0.46);
    margin-left: 0.4rem;
}

/* Empty States & Spinners */
.empty-state-box,
.search-empty-state {
    background: var(--bg-inset);
    border: 1px dashed rgba(148, 163, 184, 0.25);
    border-radius: var(--radius-md);
    padding: 1.75rem 1.25rem;
    text-align: center;
    color: var(--text-muted);
    font-size: 0.86rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.55rem;
}

.empty-state-icon {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background: rgba(34, 211, 238, 0.1);
    color: var(--cyan);
    border: 1px solid rgba(34, 211, 238, 0.25);
    display: flex;
    align-items: center;
    justify-content: center;
}

.empty-state-icon svg {
    width: 19px;
    height: 19px;
}

.search-empty-state.not-found {
    border-color: rgba(245, 158, 11, 0.45);
    color: #fde68a;
    background: rgba(245, 158, 11, 0.06);
}

.spinner-dot,
.btn-spinner {
    width: 14px;
    height: 14px;
    border-radius: 50%;
    border: 2px solid rgba(34, 211, 238, 0.25);
    border-top-color: var(--cyan);
    animation: spin 0.8s linear infinite;
    display: inline-block;
}

@keyframes spin {
    to { transform: rotate(360deg); }
}

/* Vehicle Search & Movement History */
.vehicle-search-section {
    gap: 1rem;
    border-color: rgba(34, 211, 238, 0.24);
}

.disclaimer-callout {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    padding: 0.7rem 0.95rem;
    border-radius: 9px;
    background: rgba(59, 130, 246, 0.1);
    border: 1px solid rgba(59, 130, 246, 0.32);
    color: #bfdbfe;
    font-size: 0.81rem;
}

.disclaimer-callout svg {
    width: 17px;
    height: 17px;
    color: var(--cyan);
    flex-shrink: 0;
}

.search-toolbar {
    display: flex;
    gap: 0.75rem;
    flex-wrap: wrap;
    align-items: center;
}

.search-input-wrap {
    flex: 1 1 320px;
    position: relative;
}

.search-input-icon {
    position: absolute;
    left: 0.88rem;
    top: 50%;
    transform: translateY(-50%);
    color: var(--text-muted);
    display: inline-flex;
    pointer-events: none;
}

.search-input-icon svg {
    width: 16px;
    height: 16px;
}

.search-input {
    width: 100%;
    background: var(--bg-inset);
    color: var(--text-main);
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 9px;
    padding: 0.7rem 0.95rem 0.7rem 2.5rem;
    font-size: 0.9rem;
    font-family: var(--font-mono);
    letter-spacing: 0.04em;
    outline: none;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}

.search-input::placeholder {
    font-family: var(--font-sans);
    color: var(--text-muted);
    letter-spacing: normal;
}

.search-input:focus {
    border-color: var(--cyan);
    box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.18);
}

.search-actions {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
}

.quick-plate-bar {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.quick-plate-label {
    font-size: 0.73rem;
    color: var(--text-muted);
    font-weight: 600;
}

.quick-plate-chips {
    display: flex;
    align-items: center;
    gap: 0.42rem;
    flex-wrap: wrap;
}

.btn-primary,
.btn-missing {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 0.45rem;
    border-radius: 9px;
    padding: 0.7rem 1.08rem;
    font-size: 0.82rem;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.16s ease, border-color 0.16s ease, transform 0.12s ease, box-shadow 0.16s ease;
}

.btn-primary {
    background: linear-gradient(135deg, var(--blue), #2563eb);
    color: #ffffff;
    border: 1px solid rgba(96, 165, 250, 0.65);
    box-shadow: 0 4px 16px rgba(37, 99, 235, 0.3);
}

.btn-primary:hover {
    background: linear-gradient(135deg, #2563eb, #1d4ed8);
    transform: translateY(-1px);
}

.btn-primary:disabled {
    opacity: 0.7;
    cursor: not-allowed;
    transform: none;
}

.btn-missing {
    background: rgba(245, 158, 11, 0.15);
    color: #fcd34d;
    border: 1px solid rgba(245, 158, 11, 0.48);
}

.btn-missing:hover {
    background: rgba(245, 158, 11, 0.25);
    border-color: #fbbf24;
    transform: translateY(-1px);
}

.search-feedback {
    padding: 0.62rem 0.92rem;
    border-radius: 9px;
    font-size: 0.82rem;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.4);
    color: #bfdbfe;
}

.search-feedback.is-error {
    background: rgba(239, 68, 68, 0.15);
    border-color: rgba(239, 68, 68, 0.45);
    color: #fecaca;
}

.search-feedback.is-warn {
    background: rgba(245, 158, 11, 0.15);
    border-color: rgba(245, 158, 11, 0.45);
    color: #fde68a;
}

.missing-banner {
    background: linear-gradient(90deg, rgba(245, 158, 11, 0.22), rgba(239, 68, 68, 0.1));
    border: 1px solid rgba(245, 158, 11, 0.56);
    border-left: 4px solid var(--amber);
    color: #fef3c7;
    padding: 0.76rem 1rem;
    border-radius: 9px;
    font-size: 0.83rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
}

.vehicle-search-results {
    display: flex;
    flex-direction: column;
    gap: 1rem;
}

.latest-sighting-card {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.13), rgba(34, 211, 238, 0.08));
    border: 1px solid rgba(16, 185, 129, 0.44);
    border-radius: var(--radius-md);
    padding: 1.08rem 1.25rem;
    display: flex;
    flex-direction: column;
    gap: 0.78rem;
}

.latest-sighting-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    flex-wrap: wrap;
}

.latest-eyebrow {
    display: block;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #6ee7b7;
    margin-bottom: 0.42rem;
}

.latest-plate-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    flex-wrap: wrap;
}

.status-badge-group {
    display: inline-flex;
    gap: 0.4rem;
    flex-wrap: wrap;
}

.latest-camera-box {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 0.3rem;
}

.latest-box-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.latest-location-text {
    font-size: 0.94rem;
    color: var(--text-main);
}

.latest-sighting-meta {
    display: flex;
    gap: 1.35rem;
    flex-wrap: wrap;
    font-size: 0.81rem;
    color: var(--text-secondary);
    padding-top: 0.52rem;
    border-top: 1px solid rgba(148, 163, 184, 0.18);
}

.location-disclaimer {
    font-size: 0.75rem;
    color: var(--text-muted);
    font-style: italic;
}

.vehicle-summary-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
}

.summary-stat {
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 0.78rem 0.92rem;
    display: flex;
    flex-direction: column;
    gap: 0.24rem;
}

.summary-stat span {
    font-size: 0.69rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.summary-stat strong {
    font-size: 0.88rem;
    color: var(--text-main);
    word-break: break-word;
}

.history-table-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
}

.history-table-header h4 {
    font-size: 0.95rem;
    font-weight: 700;
}

/* System Status Panel */
.system-status-panel {
    border-color: rgba(16, 185, 129, 0.24);
}

.system-status-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.88rem;
}

.sys-card {
    background: var(--bg-inset);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 0.9rem 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.26rem;
    transition: border-color 0.18s ease;
}

.sys-card:hover {
    border-color: rgba(16, 185, 129, 0.38);
}

.sys-label {
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.sys-value {
    font-size: 0.96rem;
    font-weight: 700;
    color: #6ee7b7;
}

.sys-value.is-warn {
    color: #fcd34d;
}

.sys-value.is-err {
    color: #fca5a5;
}

.sys-meta {
    font-size: 0.73rem;
    color: var(--text-muted);
}

/* Scrollbar Polish */
::-webkit-scrollbar {
    width: 7px;
    height: 7px;
}

::-webkit-scrollbar-track {
    background: rgba(4, 8, 18, 0.55);
}

::-webkit-scrollbar-thumb {
    background: rgba(148, 163, 184, 0.24);
    border-radius: 999px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(34, 211, 238, 0.45);
}

/* Responsive Breakpoints */
@media (max-width: 1280px) {
    .camera-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .kpi-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
    .system-status-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .doughnut-center {
        left: calc(50% - 72px);
    }
}

@media (max-width: 1024px) {
    .sidebar {
        transform: translateX(-100%);
        width: var(--sidebar-width) !important;
    }
    .app-shell.mobile-nav-open .sidebar {
        transform: translateX(0);
    }
    .sidebar-backdrop {
        position: fixed;
        inset: 0;
        background: rgba(2, 6, 17, 0.72);
        backdrop-filter: blur(4px);
        z-index: 35;
    }
    .sidebar-toggle-btn {
        display: none;
    }
    .mobile-menu-btn {
        display: inline-flex;
    }
    .workspace,
    .app-shell.sidebar-collapsed .workspace {
        margin-left: 0;
    }
    .charts-grid,
    .analytics-subgrid,
    .alerts-grid {
        grid-template-columns: 1fr;
    }
    .vehicle-summary-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 760px) {
    .container {
        padding: 1rem 1rem 2.2rem;
    }
    .topbar {
        padding: 0.72rem 1rem;
    }
    .topbar-clock,
    .operator-pill {
        display: none;
    }
    .camera-grid,
    .kpi-grid,
    .system-status-grid,
    .vehicle-summary-grid {
        grid-template-columns: 1fr;
    }
    .vehicle-stats-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .overview-controls {
        width: 100%;
        align-items: flex-start;
    }
    .latest-camera-box {
        align-items: flex-start;
    }
    .doughnut-center {
        left: 50%;
        top: calc(50% - 22px);
    }
}
```

---
## `static/js/dashboard.js`

```javascript
/* CityVision AI – Smart City Traffic Command Center Controller */

const CAMERA_IDS = ["CAM-01", "CAM-02", "CAM-03"];
const CAMERA_SHORT_NAMES = {
    "CAM-01": "MG Road",
    "CAM-02": "Silk Board",
    "CAM-03": "Indiranagar",
};
const CATEGORY_LABELS = ["Car", "Bike", "Bus", "Truck", "Auto-Rickshaw"];
const CATEGORY_KEYS = ["car", "bike", "bus", "truck", "auto_rickshaw"];

let densityTrendChart = null;
let categoryChart = null;
let activeAlertFilter = "ALL";
let cachedAlerts = [];
let cachedPlates = [];
let lastAlertsSignature = "";
let lastPlatesSignature = "";
let lastDistSignature = "";
const animatedValueFrames = new WeakMap();

function animateNumericValue(el, nextValue) {
    if (!el) return;
    const target = Number(nextValue);
    if (!Number.isFinite(target)) {
        el.textContent = "--";
        return;
    }

    const prevText = (el.textContent || "").replace(/,/g, "").trim();
    const start = /^\d+$/.test(prevText) ? Number(prevText) : target;

    if (start === target) {
        el.textContent = target.toLocaleString();
        return;
    }

    const prevRaf = animatedValueFrames.get(el);
    if (prevRaf) {
        cancelAnimationFrame(prevRaf);
    }

    const duration = 320;
    const startTime = performance.now();

    function step(now) {
        const progress = Math.min(1, (now - startTime) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = Math.round(start + (target - start) * eased);
        el.textContent = current.toLocaleString();
        if (progress < 1) {
            animatedValueFrames.set(el, requestAnimationFrame(step));
        } else {
            animatedValueFrames.delete(el);
        }
    }

    animatedValueFrames.set(el, requestAnimationFrame(step));
}

function initClock() {
    const dateEl = document.getElementById("clock-date");
    const timeEl = document.getElementById("clock-time");
    if (!dateEl || !timeEl) return;

    function updateClock() {
        const now = new Date();
        dateEl.textContent = now.toLocaleDateString(undefined, {
            weekday: "short",
            year: "numeric",
            month: "short",
            day: "2-digit",
        });
        timeEl.textContent = now.toLocaleTimeString(undefined, {
            hour12: false,
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
        });
    }

    updateClock();
    setInterval(updateClock, 1000);
}

function initSidebarNavigation() {
    const shell = document.getElementById("app-shell");
    const collapseBtn = document.getElementById("sidebar-collapse-btn");
    const mobileBtn = document.getElementById("mobile-menu-btn");
    const backdrop = document.getElementById("sidebar-backdrop");
    const navItems = Array.from(document.querySelectorAll(".nav-item[data-nav-target]"));

    if (shell && localStorage.getItem("cv_sidebar_collapsed") === "true") {
        shell.classList.add("sidebar-collapsed");
        if (collapseBtn) collapseBtn.setAttribute("aria-expanded", "false");
    }

    if (collapseBtn && shell) {
        collapseBtn.addEventListener("click", () => {
            const collapsed = shell.classList.toggle("sidebar-collapsed");
            collapseBtn.setAttribute("aria-expanded", String(!collapsed));
            try {
                localStorage.setItem("cv_sidebar_collapsed", String(collapsed));
            } catch (_) {
                // Ignore storage errors in restricted contexts
            }
        });
    }

    function setMobileOpen(open) {
        if (!shell || !backdrop) return;
        shell.classList.toggle("mobile-nav-open", open);
        backdrop.classList.toggle("hidden", !open);
    }

    if (mobileBtn) {
        mobileBtn.addEventListener("click", () => {
            const isOpen = shell && shell.classList.contains("mobile-nav-open");
            setMobileOpen(!isOpen);
        });
    }

    if (backdrop) {
        backdrop.addEventListener("click", () => setMobileOpen(false));
    }

    function setActiveNav(targetId) {
        navItems.forEach((n) => {
            const isActive = n.dataset.navTarget === targetId;
            n.classList.toggle("active", isActive);
            if (isActive) {
                n.setAttribute("aria-current", "true");
            } else {
                n.removeAttribute("aria-current");
            }
        });
    }

    navItems.forEach((item) => {
        item.addEventListener("click", (evt) => {
            const targetId = item.dataset.navTarget;
            const targetEl = targetId ? document.getElementById(targetId) : null;
            if (targetEl) {
                evt.preventDefault();
                targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
            }
            setActiveNav(targetId);
            setMobileOpen(false);
        });
    });

    const sectionIds = [
        "section-overview",
        "section-cameras",
        "section-analytics",
        "section-alerts",
        "vehicle-search-section",
        "section-system-status",
    ];
    const sections = sectionIds
        .map((id) => document.getElementById(id))
        .filter(Boolean);

    if ("IntersectionObserver" in window && sections.length > 0) {
        const observer = new IntersectionObserver(
            (entries) => {
                const visible = entries
                    .filter((e) => e.isIntersecting)
                    .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
                if (!visible) return;
                setActiveNav(visible.target.id);
            },
            { rootMargin: "-22% 0px -55% 0px", threshold: [0.1, 0.35] }
        );

        sections.forEach((sec) => observer.observe(sec));

        window.addEventListener(
            "scroll",
            () => {
                const nearBottom =
                    window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 40;
                if (nearBottom) {
                    setActiveNav("section-system-status");
                }
            },
            { passive: true }
        );
    }
}

function syncFullscreenIcons() {
    document.querySelectorAll(".btn-fullscreen[data-fullscreen-target]").forEach((btn) => {
        const targetId = btn.dataset.fullscreenTarget;
        const card = targetId ? document.getElementById(targetId) : null;
        if (!card) return;
        const isExpanded =
            document.fullscreenElement === card || card.classList.contains("is-theater");
        const expandIcon = btn.querySelector(".icon-expand");
        const compressIcon = btn.querySelector(".icon-compress");
        if (expandIcon) expandIcon.classList.toggle("hidden", isExpanded);
        if (compressIcon) compressIcon.classList.toggle("hidden", !isExpanded);
    });
}

function initFullscreenButtons() {
    document.querySelectorAll(".btn-fullscreen[data-fullscreen-target]").forEach((btn) => {
        btn.addEventListener("click", async () => {
            const targetId = btn.dataset.fullscreenTarget;
            const card = targetId ? document.getElementById(targetId) : null;
            if (!card) return;

            if (card.classList.contains("is-theater")) {
                card.classList.remove("is-theater");
                syncFullscreenIcons();
                return;
            }

            try {
                if (document.fullscreenElement === card) {
                    await document.exitFullscreen();
                } else if (card.requestFullscreen) {
                    await card.requestFullscreen();
                } else {
                    card.classList.add("is-theater");
                }
            } catch (_) {
                card.classList.toggle("is-theater");
            }
            syncFullscreenIcons();
        });
    });

    document.addEventListener("fullscreenchange", syncFullscreenIcons);
    document.addEventListener("keydown", (evt) => {
        if (evt.key === "Escape") {
            document.querySelectorAll(".camera-card.is-theater").forEach((card) => {
                card.classList.remove("is-theater");
            });
            syncFullscreenIcons();
        }
    });
}

function initVideoFeeds() {
    CAMERA_IDS.forEach((camId) => {
        const img = document.getElementById(`feed-${camId}`);
        const wrap = document.getElementById(`video-wrap-${camId}`);
        if (!img || !wrap) return;

        const baseSrc = img.getAttribute("src") || `/video_feed/${camId}`;
        if (img.complete && img.naturalWidth > 0) {
            wrap.classList.add("is-loaded");
        }

        img.addEventListener("load", () => {
            wrap.classList.add("is-loaded");
        });

        img.addEventListener("error", () => {
            wrap.classList.remove("is-loaded");
            setTimeout(() => {
                const sep = baseSrc.includes("?") ? "&" : "?";
                img.src = `${baseSrc}${sep}_t=${Date.now()}`;
            }, 2000);
        });
    });
}

function makeVerticalGradient(ctx, rgbaTop, rgbaBottom) {
    const grad = ctx.createLinearGradient(0, 0, 0, 260);
    grad.addColorStop(0, rgbaTop);
    grad.addColorStop(1, rgbaBottom);
    return grad;
}

function initCharts() {
    if (typeof Chart === "undefined") {
        return;
    }

    const tooltipStyle = {
        backgroundColor: "rgba(6, 11, 22, 0.94)",
        titleColor: "#f1f5f9",
        bodyColor: "#cbd5e1",
        borderColor: "rgba(34, 211, 238, 0.42)",
        borderWidth: 1,
        padding: 10,
        cornerRadius: 8,
    };

    const trendCanvas = document.getElementById("densityTrendChart");
    if (trendCanvas) {
        const trendCtx = trendCanvas.getContext("2d");
        densityTrendChart = new Chart(trendCtx, {
            type: "line",
            data: {
                labels: [],
                datasets: [
                    {
                        label: "CAM-01 · MG Road",
                        data: [],
                        borderColor: "#22d3ee",
                        backgroundColor: makeVerticalGradient(
                            trendCtx,
                            "rgba(34, 211, 238, 0.24)",
                            "rgba(34, 211, 238, 0.0)"
                        ),
                        fill: true,
                        tension: 0.36,
                        borderWidth: 2.2,
                        pointRadius: 2,
                        pointHoverRadius: 5,
                    },
                    {
                        label: "CAM-02 · Silk Board",
                        data: [],
                        borderColor: "#a855f7",
                        backgroundColor: makeVerticalGradient(
                            trendCtx,
                            "rgba(168, 85, 247, 0.22)",
                            "rgba(168, 85, 247, 0.0)"
                        ),
                        fill: true,
                        tension: 0.36,
                        borderWidth: 2.2,
                        pointRadius: 2,
                        pointHoverRadius: 5,
                    },
                    {
                        label: "CAM-03 · Indiranagar",
                        data: [],
                        borderColor: "#10b981",
                        backgroundColor: makeVerticalGradient(
                            trendCtx,
                            "rgba(16, 185, 129, 0.2)",
                            "rgba(16, 185, 129, 0.0)"
                        ),
                        fill: true,
                        tension: 0.36,
                        borderWidth: 2.2,
                        pointRadius: 2,
                        pointHoverRadius: 5,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 240 },
                interaction: { mode: "index", intersect: false },
                scales: {
                    y: {
                        min: 0,
                        max: 100,
                        ticks: { color: "#8ea0bb", font: { size: 11 } },
                        grid: { color: "rgba(148, 163, 184, 0.1)" },
                    },
                    x: {
                        ticks: { color: "#8ea0bb", maxTicksLimit: 8, font: { size: 11 } },
                        grid: { color: "rgba(148, 163, 184, 0.06)" },
                    },
                },
                plugins: {
                    tooltip: tooltipStyle,
                    legend: {
                        labels: {
                            color: "#e2e8f0",
                            usePointStyle: true,
                            boxWidth: 8,
                            font: { size: 11, weight: "600" },
                        },
                    },
                },
            },
        });
    }

    const catCanvas = document.getElementById("categoryChart");
    if (catCanvas) {
        const catCtx = catCanvas.getContext("2d");
        const isNarrow = window.innerWidth <= 760;
        categoryChart = new Chart(catCtx, {
            type: "doughnut",
            data: {
                labels: CATEGORY_LABELS,
                datasets: [
                    {
                        data: [0, 0, 0, 0, 0],
                        backgroundColor: [
                            "#22d3ee",
                            "#3b82f6",
                            "#a855f7",
                            "#f59e0b",
                            "#10b981",
                        ],
                        borderColor: "#081020",
                        borderWidth: 3,
                        hoverOffset: 6,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "66%",
                animation: { duration: 320 },
                plugins: {
                    tooltip: tooltipStyle,
                    legend: {
                        position: isNarrow ? "bottom" : "right",
                        labels: {
                            color: "#e2e8f0",
                            usePointStyle: true,
                            padding: 14,
                            font: { size: 12, weight: "500" },
                        },
                    },
                },
            },
        });

        window.addEventListener("resize", () => {
            if (!categoryChart) return;
            const nextPos = window.innerWidth <= 760 ? "bottom" : "right";
            if (categoryChart.options.plugins.legend.position !== nextPos) {
                categoryChart.options.plugins.legend.position = nextPos;
                categoryChart.update("none");
            }
        });
    }
}

function setStatusBadge(online) {
    const badge = document.getElementById("api-status-badge");
    const livePill = document.getElementById("live-monitoring-pill");
    if (badge) {
        if (online) {
            badge.textContent = "SYSTEM NOMINAL";
            badge.className = "badge badge-live";
        } else {
            badge.textContent = "API DELAYED";
            badge.className = "badge badge-offline";
        }
    }
    if (livePill) {
        livePill.classList.toggle("is-delayed", !online);
    }
}

function updateDensityPill(el, category) {
    if (!el) return;
    const cat = (category || "LOW").toUpperCase();
    el.textContent = cat;
    el.classList.remove("density-low", "density-moderate", "density-heavy");
    if (cat === "HEAVY") {
        el.classList.add("density-heavy");
    } else if (cat === "MODERATE") {
        el.classList.add("density-moderate");
    } else {
        el.classList.add("density-low");
    }
}

function highlightActiveConditionButtons(cameraId, activeCond) {
    document
        .querySelectorAll(`.btn-cond[data-camera="${cameraId}"]`)
        .forEach((btn) => {
            btn.classList.toggle("active", Boolean(activeCond) && btn.dataset.condition === activeCond);
        });
}

async function fetchJsonSafe(url, options) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 3500);
    try {
        const resp = await fetch(url, { ...options, signal: controller.signal });
        if (!resp.ok) {
            throw new Error(`HTTP ${resp.status}`);
        }
        return await resp.json();
    } finally {
        clearTimeout(timer);
    }
}

function updateCongestionBar(camId, snap) {
    const score = Math.max(0, Math.min(100, Number(snap.density_score ?? 0)));
    const occ = Number(snap.road_occupancy_pct ?? 0);
    const cat = (snap.congestion_category || "LOW").toUpperCase();

    const occEl = document.getElementById(`cong-bar-occ-${camId}`);
    const scoreEl = document.getElementById(`cong-bar-score-${camId}`);
    const pillEl = document.getElementById(`cong-bar-pill-${camId}`);
    const fillEl = document.getElementById(`cong-fill-${camId}`);
    const progEl = document.getElementById(`cong-progress-${camId}`);

    if (occEl) occEl.textContent = `${occ.toFixed(1)}%`;
    if (scoreEl) scoreEl.textContent = score.toFixed(1);
    updateDensityPill(pillEl, cat);

    if (fillEl) {
        fillEl.style.width = `${score}%`;
        fillEl.classList.remove("progress-low", "progress-moderate", "progress-heavy");
        if (cat === "HEAVY") {
            fillEl.classList.add("progress-heavy");
        } else if (cat === "MODERATE") {
            fillEl.classList.add("progress-moderate");
        } else {
            fillEl.classList.add("progress-low");
        }
    }
    if (progEl) {
        progEl.setAttribute("aria-valuenow", String(Math.round(score)));
    }
}

async function refreshAnalytics() {
    const data = await fetchJsonSafe("/api/analytics");

    animateNumericValue(
        document.getElementById("kpi-current-total"),
        data.total_current_vehicles ?? 0
    );
    animateNumericValue(
        document.getElementById("kpi-cumulative-total"),
        data.total_cumulative_vehicles ?? 0
    );

    const ocrNote = document.getElementById("ocr-mode-note");
    const sysOcrEl = document.getElementById("sys-ocr-status");
    if (ocrNote) {
        ocrNote.textContent = data.ocr_enabled
            ? "EasyOCR active (+ explicit synthetic fallback)"
            : "OCR disabled (explicit synthetic fallback only)";
    }
    if (sysOcrEl) {
        sysOcrEl.textContent = data.ocr_enabled ? "EasyOCR Active" : "Fallback Mode";
        sysOcrEl.className = data.ocr_enabled ? "sys-value" : "sys-value is-warn";
    }

    const cameras = data.cameras || {};
    const simConds = [];
    const breakdownParts = [];

    CAMERA_IDS.forEach((camId) => {
        const snap = cameras[camId] || {};
        const currentCount = Number(snap.current_vehicle_count ?? 0);
        breakdownParts.push(`${camId}: ${currentCount}`);

        const activeEl = document.getElementById(`active-${camId}`);
        const uniqueEl = document.getElementById(`unique-${camId}`);
        const occEl = document.getElementById(`occ-${camId}`);
        const scoreEl = document.getElementById(`score-${camId}`);
        const overlayCountEl = document.getElementById(`overlay-count-${camId}`);

        if (activeEl) activeEl.textContent = currentCount;
        if (uniqueEl) uniqueEl.textContent = snap.cumulative_unique_count ?? 0;
        if (occEl) occEl.textContent = `${snap.road_occupancy_pct ?? 0}%`;
        if (scoreEl) scoreEl.textContent = snap.density_score ?? 0;
        if (overlayCountEl) {
            overlayCountEl.textContent = `${currentCount} VEHICLE${currentCount === 1 ? "" : "S"}`;
        }

        const simCond = snap.sim_condition || "MODERATE";
        simConds.push(simCond);
        const simCondEl = document.getElementById(`sim-cond-${camId}`);
        if (simCondEl) simCondEl.textContent = simCond;
        highlightActiveConditionButtons(camId, simCond);

        updateDensityPill(
            document.getElementById(`congestion-${camId}`),
            snap.congestion_category
        );
        updateCongestionBar(camId, snap);
    });

    const breakdownEl = document.getElementById("kpi-cam-breakdown");
    if (breakdownEl && breakdownParts.length > 0) {
        breakdownEl.textContent = breakdownParts.join(" · ");
    }

    const unifiedCond = simConds.length > 0 && simConds.every((c) => c === simConds[0])
        ? simConds[0]
        : "";
    highlightActiveConditionButtons("ALL", unifiedCond);

    if (data.combined_distribution) {
        let totalDist = 0;
        const nextValues = CATEGORY_KEYS.map((key) => {
            const val = Number(data.combined_distribution[key] || 0);
            totalDist += val;
            animateNumericValue(document.getElementById(`vstat-${key}`), val);
            return val;
        });
        animateNumericValue(document.getElementById("vstat-total"), totalDist);
        animateNumericValue(document.getElementById("doughnut-center-total"), totalDist);

        const nextSig = nextValues.join(",");
        if (categoryChart && nextSig !== lastDistSignature) {
            lastDistSignature = nextSig;
            categoryChart.data.datasets[0].data = nextValues;
            categoryChart.update();
        }
    }
}

async function refreshHistory() {
    if (!densityTrendChart) return;
    const history = await fetchJsonSafe("/api/history?limit=25");

    const refSeries = history["CAM-01"] || [];
    const labels = refSeries.map((pt) => {
        const ts = pt.timestamp || "";
        return ts.includes("T") ? ts.split("T")[1].slice(0, 8) : ts;
    });

    densityTrendChart.data.labels = labels;
    CAMERA_IDS.forEach((camId, idx) => {
        const series = history[camId] || [];
        densityTrendChart.data.datasets[idx].data = series.map((pt) => pt.density_score ?? 0);
    });
    densityTrendChart.update("none");
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
}

function formatAlertTimestamp(isoString) {
    if (!isoString) {
        return { main: "--", sub: "", raw: "" };
    }
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) {
        return { main: isoString, sub: "", raw: isoString };
    }
    const yyyy = parsed.getUTCFullYear();
    const mm = String(parsed.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(parsed.getUTCDate()).padStart(2, "0");
    const hh = String(parsed.getUTCHours()).padStart(2, "0");
    const min = String(parsed.getUTCMinutes()).padStart(2, "0");
    const ss = String(parsed.getUTCSeconds()).padStart(2, "0");

    const diffSec = Math.max(0, Math.floor((Date.now() - parsed.getTime()) / 1000));
    let rel = `${diffSec}s ago`;
    if (diffSec >= 3600) {
        rel = `${Math.floor(diffSec / 3600)}h ago`;
    } else if (diffSec >= 60) {
        rel = `${Math.floor(diffSec / 60)}m ago`;
    }
    return {
        main: `${hh}:${min}:${ss} UTC`,
        sub: `${yyyy}-${mm}-${dd} · ${rel}`,
        raw: isoString,
    };
}

function renderCameraPill(camId) {
    const idx = CAMERA_IDS.indexOf(camId);
    const pillClass = idx >= 0 ? `cam-pill cam-pill-${idx + 1}` : "cam-pill cam-pill-1";
    const shortName = CAMERA_SHORT_NAMES[camId] || "";
    const label = shortName ? `${camId} · ${shortName}` : camId;
    return `<span class="${pillClass}">${escapeHtml(label)}</span>`;
}

function renderAlertsCards() {
    const container = document.getElementById("alerts-cards-container");
    if (!container) return;

    const filtered =
        activeAlertFilter === "ALL"
            ? cachedAlerts
            : cachedAlerts.filter((a) => a.camera_id === activeAlertFilter);

    const sig = `${activeAlertFilter}|${filtered.map((a) => `${a.id}:${a.plate_number}:${a.camera_id}:${a.alert_status}`).join(",")}`;
    if (sig === lastAlertsSignature) {
        return;
    }
    lastAlertsSignature = sig;

    if (filtered.length === 0) {
        const msg =
            activeAlertFilter === "ALL"
                ? "No synthetic stolen-vehicle alerts triggered yet."
                : `No recent stolen-vehicle alerts logged for ${activeAlertFilter}.`;
        container.innerHTML = `
            <div class="empty-state-box">
                <p>${escapeHtml(msg)}</p>
            </div>`;
        return;
    }

    container.innerHTML = filtered
        .map((a, idx) => {
            const ts = formatAlertTimestamp(a.timestamp);
            const latestClass = idx === 0 ? " is-latest" : "";
            return `
            <article class="stolen-alert-card${latestClass}">
                <div class="alert-card-left">
                    <span class="alert-card-id">#${escapeHtml(a.id)}</span>
                    <button
                        type="button"
                        class="plate-chip plate-chip-stolen plate-chip-clickable"
                        data-search-plate="${escapeHtml(a.plate_number)}"
                        title="Inspect movement history for ${escapeHtml(a.plate_number)}"
                    >${escapeHtml(a.plate_number)}</button>
                    ${renderCameraPill(a.camera_id)}
                </div>
                <div class="alert-card-right">
                    <div class="ts-cell" title="${escapeHtml(ts.raw)}">
                        <span class="ts-main">${escapeHtml(ts.main)}</span>
                        <span class="ts-sub">${escapeHtml(ts.sub)}</span>
                    </div>
                    <span class="tag tag-stolen">${escapeHtml(a.alert_status)}</span>
                </div>
            </article>`;
        })
        .join("");
}

function renderConfidenceCell(isFallback, confidence) {
    if (isFallback || confidence == null) {
        return '<span class="confidence-na" title="Synthetic fallback does not produce OCR confidence">— (Fallback)</span>';
    }
    const pct = Math.max(0, Math.min(100, Math.round(Number(confidence) * 100)));
    return `
        <div class="confidence-cell">
            <span class="confidence-track" aria-hidden="true">
                <span class="confidence-fill" style="width: ${pct}%;"></span>
            </span>
            <span>${pct}%</span>
        </div>`;
}

function renderPlatesTable() {
    const platesBody = document.getElementById("plates-table-body");
    if (!platesBody) return;

    const sig = cachedPlates
        .map((p) => `${p.camera_id}:${p.track_id}:${p.plate_number}:${p.is_synthetic_fallback}:${p.confidence}:${p.alert_status}`)
        .join("|");
    if (sig === lastPlatesSignature) {
        return;
    }
    lastPlatesSignature = sig;

    if (cachedPlates.length === 0) {
        platesBody.innerHTML = '<tr><td colspan="6" class="empty-cell">Waiting for plate reads...</td></tr>';
    } else {
        platesBody.innerHTML = cachedPlates
            .map((p) => {
                const isFallback = Boolean(p.is_synthetic_fallback);
                const methodLabel = isFallback
                    ? "SYNTHETIC FALLBACK (NOT OCR)"
                    : "EASYOCR";
                const methodClass = isFallback ? "tag-fallback" : "tag-ocr";
                const isStolen = p.alert_status === "STOLEN_ALERT";
                const statusClass = isStolen ? "tag-stolen" : "tag-normal";
                const plateClass = isStolen ? "plate-chip plate-chip-stolen" : "plate-chip";
                const plateHtml = p.plate_number
                    ? `<button type="button" class="${plateClass} plate-chip-clickable" data-search-plate="${escapeHtml(p.plate_number)}" title="Search movement history">${escapeHtml(p.plate_number)}</button>`
                    : `<span class="${plateClass}">UNREADABLE</span>`;
                return `
                <tr>
                    <td>${renderCameraPill(p.camera_id)}</td>
                    <td class="mono-cell">${escapeHtml(p.track_id)}</td>
                    <td>${plateHtml}</td>
                    <td><span class="tag ${methodClass}">${escapeHtml(methodLabel)}</span></td>
                    <td>${renderConfidenceCell(isFallback, p.confidence)}</td>
                    <td><span class="tag ${statusClass}">${escapeHtml(p.alert_status)}</span></td>
                </tr>`;
            })
            .join("");
    }

    renderQuickPlateChips();
}

function renderQuickPlateChips() {
    const bar = document.getElementById("quick-plate-bar");
    const chipsContainer = document.getElementById("quick-plate-chips");
    if (!bar || !chipsContainer) return;

    const seen = new Set();
    const candidates = [];

    cachedAlerts.forEach((a) => {
        if (a.plate_number && !seen.has(a.plate_number)) {
            seen.add(a.plate_number);
            candidates.push({ plate: a.plate_number, stolen: true });
        }
    });
    cachedPlates.forEach((p) => {
        if (p.plate_number && !seen.has(p.plate_number)) {
            seen.add(p.plate_number);
            candidates.push({ plate: p.plate_number, stolen: p.alert_status === "STOLEN_ALERT" });
        }
    });

    const top = candidates.slice(0, 5);
    if (top.length === 0) {
        bar.classList.add("hidden");
        chipsContainer.innerHTML = "";
        return;
    }

    bar.classList.remove("hidden");
    chipsContainer.innerHTML = top
        .map((item) => {
            const cls = item.stolen
                ? "plate-chip plate-chip-stolen plate-chip-clickable"
                : "plate-chip plate-chip-clickable";
            return `<button type="button" class="${cls}" data-search-plate="${escapeHtml(item.plate)}" title="Inspect history for ${escapeHtml(item.plate)}">${escapeHtml(item.plate)}</button>`;
        })
        .join("");
}

async function refreshAlerts() {
    const data = await fetchJsonSafe("/api/alerts?limit=50");
    cachedAlerts = data.alerts || [];
    cachedPlates = data.recent_plates || [];

    const banner = document.getElementById("active-alert-banner");
    if (banner) {
        if (cachedAlerts.length > 0) {
            const latest = cachedAlerts[0];
            const ts = formatAlertTimestamp(latest.timestamp);
            banner.innerHTML = `
                <span>LATEST STOLEN MATCH: <button type="button" class="plate-chip plate-chip-stolen plate-chip-clickable" data-search-plate="${escapeHtml(latest.plate_number)}">${escapeHtml(latest.plate_number)}</button> detected on <strong>${escapeHtml(latest.camera_id)}</strong></span>
                <span class="ts-sub">${escapeHtml(ts.main)}</span>
            `;
            banner.classList.remove("hidden");
        } else {
            banner.classList.add("hidden");
        }
    }

    renderAlertsCards();
    renderPlatesTable();
}

async function refreshHealth() {
    const data = await fetchJsonSafe("/api/health");
    const camCount = Array.isArray(data.cameras) ? data.cameras.length : CAMERA_IDS.length;

    const activeCamsEl = document.getElementById("kpi-active-cameras");
    if (activeCamsEl) {
        activeCamsEl.textContent = `${camCount} / ${CAMERA_IDS.length}`;
    }

    const healthBadge = document.getElementById("sys-health-badge");
    if (healthBadge) {
        const ok = data.status === "ok" && Boolean(data.worker_running);
        healthBadge.textContent = ok ? "ALL SYSTEMS ONLINE" : "WORKER STANDBY";
        healthBadge.className = ok ? "badge badge-live" : "badge badge-warn";
    }

    const workerEl = document.getElementById("sys-worker-status");
    if (workerEl) {
        workerEl.textContent = data.worker_running ? "Running (Active)" : "Standby";
        workerEl.className = data.worker_running ? "sys-value" : "sys-value is-warn";
    }

    const camStatusEl = document.getElementById("sys-camera-status");
    if (camStatusEl) {
        camStatusEl.textContent = `${camCount} / ${CAMERA_IDS.length} Active`;
        camStatusEl.className = "sys-value";
    }

    const syncEl = document.getElementById("sys-sync-time");
    if (syncEl) {
        syncEl.textContent = new Date().toLocaleTimeString(undefined, { hour12: false });
        syncEl.className = "sys-value";
    }

    const sourceEl = document.getElementById("sys-data-source");
    if (sourceEl && data.data_source) {
        sourceEl.textContent = `Mode: ${data.data_source} · SQLite persistent`;
    }
}

async function refreshDashboard() {
    try {
        await Promise.all([
            refreshAnalytics(),
            refreshHistory(),
            refreshAlerts(),
            refreshHealth(),
        ]);
        setStatusBadge(true);
    } catch (err) {
        setStatusBadge(false);
        const healthBadge = document.getElementById("sys-health-badge");
        if (healthBadge) {
            healthBadge.textContent = "CONNECTION DELAYED";
            healthBadge.className = "badge badge-offline";
        }
    }
}

function bindConditionControls() {
    document.querySelectorAll(".btn-cond").forEach((btn) => {
        btn.addEventListener("click", async () => {
            const cameraId = btn.dataset.camera;
            const condition = btn.dataset.condition;
            const feedback = document.getElementById("control-feedback");
            try {
                const res = await fetchJsonSafe("/api/condition", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ camera_id: cameraId, condition }),
                });
                if (feedback) {
                    feedback.textContent = `Updated ${res.camera_id} simulation to ${res.condition}`;
                }
                await refreshAnalytics();
            } catch (err) {
                if (feedback) {
                    feedback.textContent = "Failed to update condition; retrying...";
                }
            }
        });
    });
}

function bindAlertFilters() {
    document.querySelectorAll(".filter-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
            activeAlertFilter = btn.dataset.alertFilter || "ALL";
            document.querySelectorAll(".filter-btn").forEach((b) => {
                b.classList.toggle("active", b === btn);
            });
            renderAlertsCards();
        });
    });
}

function normalizePlateInput(raw) {
    if (!raw || typeof raw !== "string") return "";
    const trimmed = raw.trim().toUpperCase();
    if (!trimmed) return "";
    const compact = trimmed.replace(/[\s\-_.]+/g, "");
    const match = compact.match(/^([A-Z]{2})(\d{2})([A-Z]{1,2})(\d{4})$/);
    if (match) {
        return `${match[1]} ${match[2]} ${match[3]} ${match[4]}`;
    }
    return trimmed.replace(/\s+/g, " ");
}

function formatRecognitionMethodTag(method, confidence) {
    const normalized = String(method || "").toLowerCase();
    if (normalized === "easyocr") {
        const pct = confidence != null ? ` · ${Math.round(Number(confidence) * 100)}%` : "";
        return `<span class="tag tag-ocr">EASYOCR${escapeHtml(pct)}</span>`;
    }
    return '<span class="tag tag-fallback">SYNTHETIC FALLBACK (NOT OCR)</span>';
}

function formatVehicleTypeLabel(vtype) {
    if (!vtype) return "UNKNOWN";
    return String(vtype).replace(/_/g, " ").toUpperCase();
}

function setSearchFeedback(message, level = "info") {
    const el = document.getElementById("vehicle-search-feedback");
    if (!el) return;
    if (!message) {
        el.textContent = "";
        el.className = "search-feedback hidden";
        return;
    }
    el.textContent = message;
    el.className = "search-feedback";
    if (level === "error") {
        el.classList.add("is-error");
    } else if (level === "warn") {
        el.classList.add("is-warn");
    }
}

function setSearchLoading(loading) {
    const spinner = document.getElementById("search-btn-spinner");
    const btn = document.getElementById("vehicle-search-btn");
    if (spinner) spinner.classList.toggle("hidden", !loading);
    if (btn) btn.disabled = loading;
}

function renderVehicleSearchResult(data) {
    const emptyEl = document.getElementById("vehicle-search-empty");
    const resultsEl = document.getElementById("vehicle-search-results");
    const missingBanner = document.getElementById("vehicle-missing-banner");

    if (missingBanner) {
        if (data.reported_missing && data.missing_report) {
            const repTs = formatAlertTimestamp(data.missing_report.reported_at);
            missingBanner.innerHTML = `
                <div>
                    <span class="tag tag-missing">REPORTED MISSING (SYNTHETIC TEST)</span>
                    <span class="plate-chip plate-chip-stolen" style="margin-left: 0.45rem;">${escapeHtml(data.plate_number)}</span>
                    <span style="margin-left: 0.45rem;">Historical synthetic sightings only. The latest recorded camera does not indicate the vehicle's current location.</span>
                </div>
                <span class="ts-sub">Reported: ${escapeHtml(repTs.main)}</span>
            `;
            missingBanner.classList.remove("hidden");
        } else {
            missingBanner.classList.add("hidden");
            missingBanner.innerHTML = "";
        }
    }

    const sightings = data.sightings || [];
    if (!data.found || sightings.length === 0) {
        resultsEl.classList.add("hidden");
        emptyEl.classList.remove("hidden");
        emptyEl.classList.add("not-found");
        emptyEl.innerHTML = `<p>No recorded sightings found for registration number <strong>"${escapeHtml(data.plate_number)}"</strong> across CAM-01, CAM-02, or CAM-03.</p>`;
        return;
    }

    emptyEl.classList.add("hidden");
    emptyEl.classList.remove("not-found");
    resultsEl.classList.remove("hidden");

    const latest = data.latest_sighting || sightings[sightings.length - 1];
    const first = data.first_sighting || sightings[0];
    const latestTs = formatAlertTimestamp(latest.timestamp);
    const firstTs = formatAlertTimestamp(first.timestamp);

    document.getElementById("vs-latest-perm-id").textContent = data.permanent_vehicle_id || "--";
    document.getElementById("vs-latest-plate").textContent = data.plate_number;
    document.getElementById("vs-latest-type").textContent = formatVehicleTypeLabel(data.vehicle_type);

    const badgesEl = document.getElementById("vs-status-badges");
    const badges = [];
    if (data.reported_missing) {
        badges.push('<span class="tag tag-missing">REPORTED MISSING</span>');
    }
    if (data.is_stolen_watchlist) {
        badges.push('<span class="tag tag-stolen">STOLEN WATCHLIST</span>');
    }
    if (!data.reported_missing && !data.is_stolen_watchlist) {
        badges.push('<span class="tag tag-normal">SYNTHETIC RECORD</span>');
    }
    badgesEl.innerHTML = badges.join("");

    document.getElementById("vs-latest-cam-pill").innerHTML = renderCameraPill(data.latest_camera_id);
    document.getElementById("vs-latest-location").textContent = data.latest_camera_location || "--";
    document.getElementById("vs-latest-time").textContent = `${latestTs.main} (${latestTs.sub})`;
    document.getElementById("vs-latest-track").textContent = latest.track_id || "--";
    document.getElementById("vs-latest-method").innerHTML = formatRecognitionMethodTag(
        latest.recognition_method,
        latest.ocr_confidence
    );
    document.getElementById("vs-location-disclaimer").textContent =
        data.location_disclaimer ||
        "Historical synthetic sightings only. The latest recorded camera does not indicate the vehicle's current location.";

    document.getElementById("vs-sum-perm-id").textContent = data.permanent_vehicle_id || "--";
    document.getElementById("vs-sum-plate").textContent = data.plate_number;
    document.getElementById("vs-sum-type").textContent = formatVehicleTypeLabel(data.vehicle_type);
    document.getElementById("vs-sum-total").textContent = String(data.total_sightings ?? sightings.length);
    document.getElementById("vs-sum-first").textContent = `${first.camera_id} · ${firstTs.main}`;
    document.getElementById("vs-sum-latest").textContent = `${latest.camera_id} · ${latestTs.main}`;
    document.getElementById("vs-sum-cam").textContent = data.latest_camera_id || "--";
    document.getElementById("vs-sum-location").textContent = data.latest_camera_location || "--";

    document.getElementById("vs-history-count").textContent =
        `${sightings.length} chronological sighting${sightings.length === 1 ? "" : "s"}`;

    const historyBody = document.getElementById("vehicle-history-body");
    historyBody.innerHTML = sightings
        .map((s, idx) => {
            const isLatest = idx === sightings.length - 1;
            const ts = formatAlertTimestamp(s.timestamp);
            const rowClass = isLatest ? ' class="sighting-row-latest"' : "";
            const latestTag = isLatest ? '<span class="tag tag-latest">LATEST</span>' : "";
            return `
            <tr${rowClass}>
                <td class="id-cell">${idx + 1}${latestTag}</td>
                <td>${renderCameraPill(s.camera_id)}</td>
                <td>${escapeHtml(s.camera_location)}</td>
                <td title="${escapeHtml(ts.raw)}">
                    <div class="ts-cell">
                        <span class="ts-main">${escapeHtml(ts.main)}</span>
                        <span class="ts-sub">${escapeHtml(ts.sub)}</span>
                    </div>
                </td>
                <td class="mono-cell">${escapeHtml(s.track_id)}</td>
                <td><span class="tag tag-normal">${escapeHtml(formatVehicleTypeLabel(s.vehicle_type))}</span></td>
                <td>${formatRecognitionMethodTag(s.recognition_method, s.ocr_confidence)}</td>
            </tr>`;
        })
        .join("");
}

async function performVehicleSearch(rawInput) {
    const normalized = normalizePlateInput(rawInput);
    const inputEl = document.getElementById("vehicle-plate-input");
    if (inputEl && normalized) {
        inputEl.value = normalized;
    }
    if (!normalized) {
        setSearchFeedback("Please enter a registration number to search.", "error");
        return;
    }

    setSearchFeedback("");
    setSearchLoading(true);
    try {
        const resp = await fetch(`/api/vehicle/search?plate=${encodeURIComponent(normalized)}`);
        const data = await resp.json();
        if (!resp.ok) {
            setSearchFeedback(data.error || `Search failed (HTTP ${resp.status})`, "error");
            return;
        }
        renderVehicleSearchResult(data);
    } catch (err) {
        setSearchFeedback("Unable to query vehicle search API right now.", "error");
    } finally {
        setSearchLoading(false);
    }
}

async function performReportMissing(rawInput) {
    const normalized = normalizePlateInput(rawInput);
    const inputEl = document.getElementById("vehicle-plate-input");
    if (inputEl && normalized) {
        inputEl.value = normalized;
    }
    if (!normalized) {
        setSearchFeedback("Enter a synthetic registration number before marking as missing.", "error");
        return;
    }

    try {
        const resp = await fetch("/api/vehicle/report-missing", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ plate: normalized }),
        });
        const data = await resp.json();
        if (!resp.ok) {
            setSearchFeedback(data.error || `Failed to report missing (HTTP ${resp.status})`, "error");
            return;
        }
        setSearchFeedback(
            `Marked synthetic test vehicle ${data.plate_number} as REPORTED MISSING. Displaying historical sightings.`,
            "warn"
        );
        await performVehicleSearch(data.plate_number);
    } catch (err) {
        setSearchFeedback("Unable to submit missing-vehicle report right now.", "error");
    }
}

function bindVehicleSearchControls() {
    const form = document.getElementById("vehicle-search-form");
    const input = document.getElementById("vehicle-plate-input");
    const missingBtn = document.getElementById("report-missing-btn");

    if (form && input) {
        form.addEventListener("submit", (evt) => {
            evt.preventDefault();
            performVehicleSearch(input.value);
        });
    }

    if (missingBtn && input) {
        missingBtn.addEventListener("click", () => {
            performReportMissing(input.value);
        });
    }

    document.addEventListener("click", (evt) => {
        const chip = evt.target.closest("[data-search-plate]");
        if (!chip) return;
        const plate = chip.dataset.searchPlate;
        if (!plate) return;
        if (input) {
            input.value = plate;
        }
        performVehicleSearch(plate);
        const section = document.getElementById("vehicle-search-section");
        if (section) {
            section.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    });
}

document.addEventListener("DOMContentLoaded", () => {
    initClock();
    initSidebarNavigation();
    initFullscreenButtons();
    initVideoFeeds();
    initCharts();
    bindConditionControls();
    bindAlertFilters();
    bindVehicleSearchControls();
    refreshDashboard();
    setInterval(refreshDashboard, 1500);
});
```

---
## `templates/dashboard.html`

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CityVision AI – Smart City Traffic Command Center</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
</head>
<body>
    <!-- Subtle Ambient Command Grid -->
    <div class="command-backdrop-grid" aria-hidden="true"></div>

    <div class="app-shell" id="app-shell">
        <!-- Mobile Sidebar Backdrop -->
        <div id="sidebar-backdrop" class="sidebar-backdrop hidden" aria-hidden="true"></div>

        <!-- Collapsible Left Sidebar -->
        <aside class="sidebar" id="sidebar" aria-label="Primary Navigation">
            <div class="sidebar-brand">
                <div class="brand-logo" aria-hidden="true">
                    <svg viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <rect x="2" y="2" width="32" height="32" rx="9" fill="url(#cvLogoGrad)" fill-opacity="0.18" stroke="url(#cvLogoGrad)" stroke-width="1.5"/>
                        <path d="M9.5 18.5C9.5 13.8056 13.3056 10 18 10C22.6944 10 26.5 13.8056 26.5 18.5" stroke="#22D3EE" stroke-width="2" stroke-linecap="round"/>
                        <circle cx="18" cy="18.5" r="3.4" fill="#3B82F6" stroke="#E0F2FE" stroke-width="1.2"/>
                        <path d="M11.5 25H24.5" stroke="#A855F7" stroke-width="2" stroke-linecap="round"/>
                        <circle cx="27" cy="9" r="2" fill="#10B981"/>
                        <defs>
                            <linearGradient id="cvLogoGrad" x1="2" y1="2" x2="34" y2="34" gradientUnits="userSpaceOnUse">
                                <stop stop-color="#22D3EE"/>
                                <stop offset="0.5" stop-color="#3B82F6"/>
                                <stop offset="1" stop-color="#A855F7"/>
                            </linearGradient>
                        </defs>
                    </svg>
                </div>
                <div class="brand-text">
                    <span class="brand-name">CityVision AI</span>
                    <span class="brand-tag">Traffic Command</span>
                </div>
                <button
                    type="button"
                    id="sidebar-collapse-btn"
                    class="sidebar-toggle-btn"
                    title="Toggle sidebar"
                    aria-label="Collapse or expand sidebar"
                    aria-expanded="true"
                >
                    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12.5 5L7.5 10L12.5 15"/>
                    </svg>
                </button>
            </div>

            <div class="sidebar-nav-section-label">COMMAND MODULES</div>

            <nav class="sidebar-nav">
                <a href="#section-overview" class="nav-item active" data-nav-target="section-overview" title="Overview">
                    <span class="nav-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                            <rect x="3" y="3" width="7" height="7" rx="1.5"/>
                            <rect x="14" y="3" width="7" height="7" rx="1.5"/>
                            <rect x="3" y="14" width="7" height="7" rx="1.5"/>
                            <rect x="14" y="14" width="7" height="7" rx="1.5"/>
                        </svg>
                    </span>
                    <span class="nav-label">Overview</span>
                </a>
                <a href="#section-cameras" class="nav-item" data-nav-target="section-cameras" title="Live Camera Monitoring">
                    <span class="nav-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14v-4z"/>
                            <rect x="3" y="6" width="12" height="12" rx="2"/>
                        </svg>
                    </span>
                    <span class="nav-label">Live Camera Monitoring</span>
                </a>
                <a href="#section-analytics" class="nav-item" data-nav-target="section-analytics" title="Traffic Analytics">
                    <span class="nav-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M3 3v18h18"/>
                            <path d="M7 14l4-4 4 3 5-6"/>
                        </svg>
                    </span>
                    <span class="nav-label">Traffic Analytics</span>
                </a>
                <a href="#vehicle-search-section" class="nav-item" data-nav-target="vehicle-search-section" title="Vehicle Search &amp; History">
                    <span class="nav-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                            <circle cx="11" cy="11" r="7"/>
                            <path d="M21 21l-4.35-4.35"/>
                        </svg>
                    </span>
                    <span class="nav-label">Vehicle Search &amp; History</span>
                </a>
                <a href="#section-alerts" class="nav-item" data-nav-target="section-alerts" title="Stolen Vehicle Alerts">
                    <span class="nav-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                            <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
                            <line x1="12" y1="9" x2="12" y2="13"/>
                            <line x1="12" y1="17" x2="12.01" y2="17"/>
                        </svg>
                    </span>
                    <span class="nav-label">Stolen Vehicle Alerts</span>
                </a>
                <a href="#section-system-status" class="nav-item" data-nav-target="section-system-status" title="System Status">
                    <span class="nav-icon" aria-hidden="true">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                            <rect x="2" y="3" width="20" height="7" rx="1.5"/>
                            <rect x="2" y="14" width="20" height="7" rx="1.5"/>
                            <circle cx="6" cy="6.5" r="1"/>
                            <circle cx="6" cy="17.5" r="1"/>
                        </svg>
                    </span>
                    <span class="nav-label">System Status</span>
                </a>
            </nav>

            <div class="sidebar-footer">
                <div class="sidebar-sim-card">
                    <div class="sim-indicator-row">
                        <span class="pulse-dot pulse-cyan"></span>
                        <span class="sim-label">SYNTHETIC SIMULATION</span>
                    </div>
                    <p class="sim-note">OpenCV tracking, density analytics, SQLite history &amp; ANPR test pipeline</p>
                </div>
            </div>
        </aside>

        <!-- Main Workspace -->
        <div class="workspace">
            <!-- Top Command Bar -->
            <header class="topbar">
                <div class="topbar-left">
                    <button type="button" id="mobile-menu-btn" class="mobile-menu-btn" aria-label="Open navigation menu">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
                            <line x1="3" y1="6" x2="21" y2="6"/>
                            <line x1="3" y1="12" x2="21" y2="12"/>
                            <line x1="3" y1="18" x2="21" y2="18"/>
                        </svg>
                    </button>
                    <div class="topbar-title-wrap">
                        <span class="topbar-eyebrow">CITYVISION AI · URBAN TELEMETRY GRID</span>
                        <h1 class="topbar-title">SMART CITY TRAFFIC COMMAND CENTER</h1>
                    </div>
                </div>

                <div class="topbar-right">
                    <div id="live-monitoring-pill" class="live-monitoring-pill" title="Real-time telemetry stream (1.5s poll)">
                        <span class="pulse-dot pulse-green"></span>
                        <span>LIVE MONITORING</span>
                    </div>

                    <div class="topbar-clock" id="topbar-clock" aria-label="Current date and time">
                        <span class="clock-date" id="clock-date">--</span>
                        <span class="clock-time" id="clock-time">--:--:--</span>
                    </div>

                    <span id="api-status-badge" class="badge badge-live">CONNECTING...</span>

                    <div class="operator-pill" title="CityVision AI Command Node">
                        <div class="operator-avatar" aria-hidden="true">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M12 2L4 5v6.09c0 5.05 3.41 9.76 8 10.91 4.59-1.15 8-5.86 8-10.91V5l-8-3z"/>
                                <path d="M9 12l2 2 4-4"/>
                            </svg>
                        </div>
                        <div class="operator-meta">
                            <span class="operator-name">CityVision Ops</span>
                            <span class="operator-role">Command Node #01</span>
                        </div>
                    </div>
                </div>
            </header>

            <main class="container">
                <!-- 1. Overview Section -->
                <section id="section-overview" class="overview-section" aria-label="Overview and Key Performance Indicators">
                    <div class="overview-header glass-panel">
                        <div class="overview-copy">
                            <div class="overview-badges">
                                <span class="badge badge-sim">SYNTHETIC SIMULATION</span>
                                <span class="badge badge-cyan">MULTI-CORRIDOR TELEMETRY</span>
                                <span class="badge badge-purple">ANPR SURVEILLANCE</span>
                            </div>
                            <h2>Intelligent Urban Traffic Monitoring</h2>
                            <p>Real-time vehicle detection, traffic analytics and ANPR surveillance.</p>
                        </div>

                        <div class="overview-controls">
                            <div class="overview-ctrl-head">
                                <span class="overview-ctrl-label">Global Traffic Simulation Control</span>
                                <span class="ctrl-hint">All 3 Junctions</span>
                            </div>
                            <div class="control-group global-controls">
                                {% for cond in conditions %}
                                <button type="button" class="btn-cond" data-camera="ALL" data-condition="{{ cond }}">{{ cond }}</button>
                                {% endfor %}
                            </div>
                            <span id="control-feedback" class="ctrl-feedback">Adjust simulated traffic density across all 3 corridors</span>
                        </div>
                    </div>

                    <!-- KPI Cards -->
                    <div class="kpi-grid">
                        <article class="kpi-card kpi-cyan">
                            <div class="kpi-top">
                                <span class="kpi-label">Active Vehicles</span>
                                <span class="kpi-icon kpi-icon-cyan" aria-hidden="true">
                                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                                        <path d="M5 17h14M6 17l1.5-5h9L18 17M7.5 12L9 7.5h6l1.5 4.5"/>
                                        <circle cx="7.5" cy="17.5" r="1.5"/>
                                        <circle cx="16.5" cy="17.5" r="1.5"/>
                                    </svg>
                                </span>
                            </div>
                            <strong id="kpi-current-total" class="kpi-value">--</strong>
                            <span id="kpi-cam-breakdown" class="kpi-meta">Live OpenCV tracked across corridors</span>
                        </article>

                        <article class="kpi-card kpi-purple">
                            <div class="kpi-top">
                                <span class="kpi-label">Total Vehicles Tracked</span>
                                <span class="kpi-icon kpi-icon-purple" aria-hidden="true">
                                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                                        <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4"/>
                                        <circle cx="12" cy="12" r="4"/>
                                    </svg>
                                </span>
                            </div>
                            <strong id="kpi-cumulative-total" class="kpi-value">--</strong>
                            <span class="kpi-meta">Cumulative unique vehicles by TRACK-ID</span>
                        </article>

                        <article class="kpi-card kpi-green">
                            <div class="kpi-top">
                                <span class="kpi-label">Active Cameras</span>
                                <span class="kpi-icon kpi-icon-green" aria-hidden="true">
                                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                                        <path d="M23 7l-7 5 7 5V7z"/>
                                        <rect x="1" y="5" width="15" height="14" rx="2"/>
                                    </svg>
                                </span>
                            </div>
                            <strong id="kpi-active-cameras" class="kpi-value">{{ cameras|length }} / {{ cameras|length }}</strong>
                            <span id="kpi-cameras-meta" class="kpi-meta">All MJPEG surveillance feeds online</span>
                        </article>
                    </div>
                </section>

                <!-- 2. Live Camera Monitoring Section -->
                <section id="section-cameras" class="command-section" aria-label="Live Camera Monitoring">
                    <div class="section-heading">
                        <div>
                            <h3>Live Camera Monitoring</h3>
                            <p>Real-time OpenCV vehicle detection, centroid tracking &amp; multi-corridor MJPEG surveillance</p>
                        </div>
                        <div class="section-heading-meta">
                            <span class="badge badge-live">{{ cameras|length }} STREAMS ACTIVE</span>
                        </div>
                    </div>

                    <div class="camera-grid">
                        {% for cam_id, cam in cameras.items() %}
                        <article class="camera-card" id="card-{{ cam_id }}">
                            <div class="camera-header">
                                <div class="camera-title-block">
                                    <div class="camera-id-row">
                                        <span class="cam-code">{{ cam_id }}</span>
                                        <span class="live-feed-pill">
                                            <span class="pulse-dot pulse-green"></span>
                                            LIVE
                                        </span>
                                    </div>
                                    <h4>{{ cam.name }}</h4>
                                    <span class="camera-loc">{{ cam.location }}</span>
                                </div>

                                <div class="camera-header-badges">
                                    <span id="congestion-{{ cam_id }}" class="density-pill density-low">--</span>
                                    <button
                                        type="button"
                                        class="btn-icon btn-fullscreen"
                                        data-fullscreen-target="card-{{ cam_id }}"
                                        title="Toggle full-screen view for {{ cam_id }}"
                                        aria-label="Toggle full-screen view for {{ cam_id }}"
                                    >
                                        <svg class="icon-expand" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                            <path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>
                                        </svg>
                                        <svg class="icon-compress hidden" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                            <path d="M4 14h6v6M20 10h-6V4M14 10l7-7M3 21l7-7"/>
                                        </svg>
                                    </button>
                                </div>
                            </div>

                            <div class="video-wrapper" id="video-wrap-{{ cam_id }}">
                                <div class="video-skeleton" id="skeleton-{{ cam_id }}" aria-hidden="true">
                                    <span class="spinner-dot"></span>
                                    <span>Connecting {{ cam_id }} MJPEG stream...</span>
                                </div>
                                <img
                                    id="feed-{{ cam_id }}"
                                    src="{{ url_for('video_feed', camera_id=cam_id) }}"
                                    alt="Live synthetic camera feed for {{ cam_id }}"
                                    data-cam-id="{{ cam_id }}"
                                >
                                <div class="hud-reticle" aria-hidden="true">
                                    <span class="hud-corner hud-tl"></span>
                                    <span class="hud-corner hud-tr"></span>
                                    <span class="hud-corner hud-bl"></span>
                                    <span class="hud-corner hud-br"></span>
                                </div>
                                <div class="video-overlay-top">
                                    <span class="overlay-chip">{{ cam_id }} · {{ cam.width }}×{{ cam.height }}</span>
                                    <span class="overlay-chip overlay-chip-live">● REC · {{ cam.fps }} FPS</span>
                                </div>
                                <div class="video-overlay-bottom">
                                    <span class="overlay-chip overlay-chip-subtle">ROI TRACKER ACTIVE</span>
                                    <span class="overlay-chip overlay-chip-subtle" id="overlay-count-{{ cam_id }}">-- VEHICLES</span>
                                </div>
                            </div>

                            <div class="camera-metrics">
                                <div class="metric-item">
                                    <span>Active Vehicles</span>
                                    <strong id="active-{{ cam_id }}">--</strong>
                                </div>
                                <div class="metric-item">
                                    <span>Unique Tracked</span>
                                    <strong id="unique-{{ cam_id }}">--</strong>
                                </div>
                                <div class="metric-item">
                                    <span>Occupancy</span>
                                    <strong id="occ-{{ cam_id }}">--%</strong>
                                </div>
                                <div class="metric-item">
                                    <span>Density Score</span>
                                    <strong id="score-{{ cam_id }}">--</strong>
                                </div>
                            </div>

                            <div class="camera-controls">
                                <span class="ctrl-label">Traffic Condition: <strong id="sim-cond-{{ cam_id }}">--</strong></span>
                                <div class="control-group">
                                    {% for cond in conditions %}
                                    <button type="button" class="btn-cond btn-sm" data-camera="{{ cam_id }}" data-condition="{{ cond }}">{{ cond }}</button>
                                    {% endfor %}
                                </div>
                            </div>
                        </article>
                        {% endfor %}
                    </div>
                </section>

                <!-- 3. Traffic Analytics Section -->
                <section id="section-analytics" class="command-section" aria-label="Traffic Analytics">
                    <div class="section-heading">
                        <div>
                            <h3>Traffic Analytics</h3>
                            <p>Vehicle classification distribution, rolling density telemetry &amp; corridor congestion index</p>
                        </div>
                        <div class="section-heading-meta">
                            <span class="badge badge-purple">REAL-TIME TELEMETRY</span>
                        </div>
                    </div>

                    <div class="charts-grid">
                        <div class="panel glass-panel analytics-panel">
                            <div class="panel-header">
                                <div>
                                    <h4>Traffic Density Trend</h4>
                                    <span class="panel-note">Rolling corridor density score (0–100 scale)</span>
                                </div>
                                <span class="badge badge-purple">LINE SERIES</span>
                            </div>
                            <div class="chart-box">
                                <canvas id="densityTrendChart"></canvas>
                            </div>
                        </div>

                        <div class="panel glass-panel analytics-panel">
                            <div class="panel-header">
                                <div>
                                    <h4>Vehicle Type Distribution</h4>
                                    <span class="panel-note">Active vision-classified fleet mix</span>
                                </div>
                                <span class="badge badge-cyan">DOUGHNUT</span>
                            </div>
                            <div class="chart-box chart-box-doughnut">
                                <canvas id="categoryChart"></canvas>
                                <div class="doughnut-center" aria-hidden="true">
                                    <strong id="doughnut-center-total">0</strong>
                                    <span>ACTIVE</span>
                                </div>
                            </div>
                        </div>
                    </div>

                    <!-- Congestion Level Visualization & Vehicle Count Statistics -->
                    <div class="analytics-subgrid">
                        <div class="panel glass-panel analytics-panel">
                            <div class="panel-header">
                                <div>
                                    <h4>Corridor Congestion Levels</h4>
                                    <span class="panel-note">Density score &amp; road occupancy per junction</span>
                                </div>
                                <span class="badge badge-sim">LIVE INDEX</span>
                            </div>
                            <div class="congestion-bars" id="congestion-bars">
                                {% for cam_id, cam in cameras.items() %}
                                <div class="congestion-row" id="cong-row-{{ cam_id }}">
                                    <div class="congestion-row-head">
                                        <span class="congestion-cam-label">
                                            <strong>{{ cam_id }}</strong> · {{ cam.name }}
                                        </span>
                                        <span class="congestion-stats">
                                            <span id="cong-bar-occ-{{ cam_id }}">0%</span> occ ·
                                            <strong id="cong-bar-score-{{ cam_id }}">0</strong>/100
                                            <span id="cong-bar-pill-{{ cam_id }}" class="density-pill density-low">LOW</span>
                                        </span>
                                    </div>
                                    <div class="progress-track" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="0" id="cong-progress-{{ cam_id }}">
                                        <div class="progress-fill progress-low" id="cong-fill-{{ cam_id }}" style="width: 0%;"></div>
                                    </div>
                                </div>
                                {% endfor %}
                            </div>
                        </div>

                        <div class="panel glass-panel analytics-panel">
                            <div class="panel-header">
                                <div>
                                    <h4>Vehicle Count Statistics</h4>
                                    <span class="panel-note">Active detected vehicles by category</span>
                                </div>
                                <span class="badge badge-purple">FLEET MIX</span>
                            </div>
                            <div class="vehicle-stats-grid" id="vehicle-stats-grid">
                                <div class="vstat-tile">
                                    <span class="vstat-label"><i class="vstat-dot dot-cyan"></i>Cars</span>
                                    <strong class="vstat-val" id="vstat-car">0</strong>
                                </div>
                                <div class="vstat-tile">
                                    <span class="vstat-label"><i class="vstat-dot dot-blue"></i>Bikes</span>
                                    <strong class="vstat-val" id="vstat-bike">0</strong>
                                </div>
                                <div class="vstat-tile">
                                    <span class="vstat-label"><i class="vstat-dot dot-purple"></i>Buses</span>
                                    <strong class="vstat-val" id="vstat-bus">0</strong>
                                </div>
                                <div class="vstat-tile">
                                    <span class="vstat-label"><i class="vstat-dot dot-amber"></i>Trucks</span>
                                    <strong class="vstat-val" id="vstat-truck">0</strong>
                                </div>
                                <div class="vstat-tile">
                                    <span class="vstat-label"><i class="vstat-dot dot-green"></i>Auto-Rickshaws</span>
                                    <strong class="vstat-val" id="vstat-auto_rickshaw">0</strong>
                                </div>
                                <div class="vstat-tile vstat-tile-total">
                                    <span class="vstat-label">Active Fleet Total</span>
                                    <strong class="vstat-val" id="vstat-total">0</strong>
                                </div>
                            </div>
                        </div>
                    </div>
                </section>

                <!-- 4. ANPR & Stolen Vehicle Alerts Section -->
                <section id="section-alerts" class="command-section" aria-label="Stolen Vehicle Alerts and ANPR Detections">
                    <div class="section-heading">
                        <div>
                            <h3>ANPR &amp; Stolen Vehicle Alerts</h3>
                            <p>Automated number plate recognition stream &amp; synthetic watchlist matching</p>
                        </div>
                        <div class="section-heading-meta">
                            <span class="badge badge-warn">SYNTHETIC TEST ALERTS</span>
                        </div>
                    </div>

                    <div class="alerts-grid">
                        <!-- Stolen Vehicle Matches (Red Alert Cards) -->
                        <div class="panel glass-panel alert-panel">
                            <div class="panel-header panel-header-wrap">
                                <div class="panel-title-group">
                                    <h4>Stolen Vehicle Watchlist Matches</h4>
                                </div>
                                <div class="alert-toolbar">
                                    <div class="filter-bar" role="group" aria-label="Filter alerts by camera">
                                        <button type="button" class="filter-btn active" data-alert-filter="ALL">All</button>
                                        {% for cam_id in cameras %}
                                        <button type="button" class="filter-btn" data-alert-filter="{{ cam_id }}">{{ cam_id }}</button>
                                        {% endfor %}
                                    </div>
                                </div>
                            </div>

                            <div id="active-alert-banner" class="alert-banner hidden"></div>

                            <div id="alerts-cards-container" class="alerts-cards-list" aria-live="polite">
                                <div class="empty-state-box">
                                    <span class="spinner-dot" aria-hidden="true"></span>
                                    <p>Waiting for synthetic stolen-vehicle alert checks...</p>
                                </div>
                            </div>
                        </div>

                        <!-- Recent ANPR Plate Detections -->
                        <div class="panel glass-panel">
                            <div class="panel-header panel-header-wrap">
                                <div>
                                    <h4>Recent ANPR Plate Detections</h4>
                                    <span id="ocr-mode-note" class="panel-note">Checking OCR status...</span>
                                </div>
                                <div class="anpr-legend">
                                    <span class="tag tag-ocr">EasyOCR</span>
                                    <span class="tag tag-fallback">Synthetic Fallback</span>
                                </div>
                            </div>
                            <div class="table-wrap table-wrap-alerts">
                                <table class="data-table">
                                    <thead>
                                        <tr>
                                            <th class="col-cam">Camera</th>
                                            <th>Track ID</th>
                                            <th class="col-plate">Plate</th>
                                            <th>Recognition Method</th>
                                            <th>OCR Confidence</th>
                                            <th class="col-status">Status</th>
                                        </tr>
                                    </thead>
                                    <tbody id="plates-table-body">
                                        <tr><td colspan="6" class="empty-cell">Waiting for plate reads...</td></tr>
                                    </tbody>
                                </table>
                            </div>
                        </div>
                    </div>
                </section>

                <!-- 5. Vehicle Search & Movement History Section -->
                <section class="panel glass-panel vehicle-search-section" id="vehicle-search-section" aria-label="Vehicle Search &amp; Movement History">
                    <div class="panel-header panel-header-wrap">
                        <div class="panel-title-group">
                            <h3>Vehicle Search &amp; Movement History</h3>
                            <span class="badge badge-sim">SYNTHETIC TEST DATA</span>
                            <span class="badge badge-history">HISTORICAL SIGHTINGS ONLY</span>
                        </div>
                        <span class="panel-note">Query any registration plate across CAM-01, CAM-02 &amp; CAM-03 (or click any plate chip above)</span>
                    </div>

                    <div class="disclaimer-callout" role="note">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                            <circle cx="12" cy="12" r="10"/>
                            <line x1="12" y1="16" x2="12" y2="12"/>
                            <line x1="12" y1="8" x2="12.01" y2="8"/>
                        </svg>
                        <span>Historical synthetic sightings only. The latest recorded camera does not indicate the vehicle's current location.</span>
                    </div>

                    <form id="vehicle-search-form" class="search-toolbar" novalidate>
                        <div class="search-input-wrap">
                            <label for="vehicle-plate-input" class="sr-only">Vehicle Registration Number</label>
                            <span class="search-input-icon" aria-hidden="true">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                                    <circle cx="11" cy="11" r="8"/>
                                    <path d="M21 21l-4.35-4.35"/>
                                </svg>
                            </span>
                            <input
                                id="vehicle-plate-input"
                                type="text"
                                class="search-input"
                                maxlength="32"
                                autocomplete="off"
                                placeholder="Enter registration number (e.g. KA 01 AB 1042 or ka01ab1042)"
                            >
                        </div>
                        <div class="search-actions">
                            <button type="submit" id="vehicle-search-btn" class="btn-primary">
                                <span id="search-btn-spinner" class="btn-spinner hidden" aria-hidden="true"></span>
                                Search History
                            </button>
                            <button type="button" id="report-missing-btn" class="btn-missing">Report Missing Vehicle</button>
                        </div>
                    </form>

                    <div id="quick-plate-bar" class="quick-plate-bar hidden">
                        <span class="quick-plate-label">Recent Detected Plates:</span>
                        <div id="quick-plate-chips" class="quick-plate-chips"></div>
                    </div>

                    <div id="vehicle-search-feedback" class="search-feedback hidden" role="status"></div>

                    <div id="vehicle-missing-banner" class="missing-banner hidden"></div>

                    <div id="vehicle-search-empty" class="search-empty-state">
                        <div class="empty-state-icon" aria-hidden="true">
                            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
                                <circle cx="11" cy="11" r="7"/>
                                <path d="M21 21l-4.35-4.35"/>
                            </svg>
                        </div>
                        <p>Enter a synthetic registration number above to inspect permanent vehicle ID, historical camera sightings, and movement timeline across CAM-01, CAM-02, and CAM-03.</p>
                    </div>

                    <div id="vehicle-search-results" class="vehicle-search-results hidden">
                        <!-- Prominent Latest Sighting Card -->
                        <div class="latest-sighting-card" id="latest-sighting-card">
                            <div class="latest-sighting-top">
                                <div>
                                    <span class="latest-eyebrow">Latest Recorded Sighting (Historical — Not Current Location)</span>
                                    <div class="latest-plate-row">
                                        <span id="vs-latest-perm-id" class="plate-chip mono-cell">--</span>
                                        <span id="vs-latest-plate" class="plate-chip plate-chip-lg">--</span>
                                        <span id="vs-latest-type" class="tag tag-normal">--</span>
                                        <span id="vs-status-badges" class="status-badge-group"></span>
                                    </div>
                                </div>
                                <div class="latest-camera-box">
                                    <span class="latest-box-label">Latest Recorded Camera &amp; Location</span>
                                    <div id="vs-latest-cam-pill"></div>
                                    <strong id="vs-latest-location" class="latest-location-text">--</strong>
                                </div>
                            </div>
                            <div class="latest-sighting-meta">
                                <span><strong>Timestamp (UTC):</strong> <span id="vs-latest-time">--</span></span>
                                <span><strong>Camera Track ID:</strong> <span id="vs-latest-track" class="mono-cell">--</span></span>
                                <span><strong>OCR Method:</strong> <span id="vs-latest-method">--</span></span>
                            </div>
                            <p id="vs-location-disclaimer" class="location-disclaimer"></p>
                        </div>

                        <!-- Summary Metrics Grid -->
                        <div class="vehicle-summary-grid">
                            <div class="summary-stat">
                                <span>Permanent Vehicle ID</span>
                                <strong id="vs-sum-perm-id" class="mono-cell">--</strong>
                            </div>
                            <div class="summary-stat">
                                <span>Registration Number</span>
                                <strong id="vs-sum-plate" class="mono-cell">--</strong>
                            </div>
                            <div class="summary-stat">
                                <span>Vehicle Type</span>
                                <strong id="vs-sum-type">--</strong>
                            </div>
                            <div class="summary-stat">
                                <span>Total Sightings</span>
                                <strong id="vs-sum-total">0</strong>
                            </div>
                            <div class="summary-stat">
                                <span>First Sighting</span>
                                <strong id="vs-sum-first">--</strong>
                            </div>
                            <div class="summary-stat">
                                <span>Latest Sighting</span>
                                <strong id="vs-sum-latest">--</strong>
                            </div>
                            <div class="summary-stat">
                                <span>Latest Camera ID</span>
                                <strong id="vs-sum-cam">--</strong>
                            </div>
                            <div class="summary-stat">
                                <span>Latest Recorded Location</span>
                                <strong id="vs-sum-location">--</strong>
                            </div>
                        </div>

                        <!-- Chronological Movement History Table -->
                        <div class="history-table-header">
                            <h4>Complete Chronological Movement History</h4>
                            <span id="vs-history-count" class="panel-note">0 sightings</span>
                        </div>
                        <div class="table-wrap table-wrap-history">
                            <table class="data-table history-table">
                                <thead>
                                    <tr>
                                        <th class="col-id">#</th>
                                        <th class="col-cam">Camera</th>
                                        <th>Location</th>
                                        <th class="col-time">Timestamp (UTC)</th>
                                        <th>Camera Track ID</th>
                                        <th>Vehicle Type</th>
                                        <th>OCR Method</th>
                                    </tr>
                                </thead>
                                <tbody id="vehicle-history-body">
                                    <tr><td colspan="7" class="empty-cell">No sightings to display.</td></tr>
                                </tbody>
                            </table>
                        </div>
                    </div>
                </section>

                <!-- 6. System Status Section -->
                <section id="section-system-status" class="command-section" aria-label="System Status">
                    <div class="panel glass-panel system-status-panel">
                        <div class="panel-header panel-header-wrap">
                            <div>
                                <h4>System Status &amp; Pipeline Diagnostics</h4>
                                <span class="panel-note">Live health checks from Flask backend, OpenCV pipeline &amp; SQLite store</span>
                            </div>
                            <span id="sys-health-badge" class="badge badge-live">CHECKING...</span>
                        </div>

                        <div class="system-status-grid">
                            <div class="sys-card">
                                <span class="sys-label">Backend Worker</span>
                                <strong id="sys-worker-status" class="sys-value">--</strong>
                                <span class="sys-meta">Flask threaded telemetry loop</span>
                            </div>
                            <div class="sys-card">
                                <span class="sys-label">Camera Pipeline</span>
                                <strong id="sys-camera-status" class="sys-value">--</strong>
                                <span class="sys-meta">OpenCV multi-camera tracker</span>
                            </div>
                            <div class="sys-card">
                                <span class="sys-label">ANPR Recognition</span>
                                <strong id="sys-ocr-status" class="sys-value">--</strong>
                                <span class="sys-meta">EasyOCR + explicit synthetic fallback</span>
                            </div>
                            <div class="sys-card">
                                <span class="sys-label">Data Source &amp; Sync</span>
                                <strong id="sys-sync-time" class="sys-value">--</strong>
                                <span id="sys-data-source" class="sys-meta">SQLite persistent test storage</span>
                            </div>
                        </div>
                    </div>
                </section>
            </main>
        </div>
    </div>

    <script src="{{ url_for('static', filename='js/dashboard.js') }}"></script>
</body>
</html>
```

---
## `tests/__init__.py`

```python
"""Unit and integration tests for CityVision AI."""
```

---
## `tests/test_analytics.py`

```python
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
```

---
## `tests/test_anpr.py`

```python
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
```

---
## `tests/test_app.py`

```python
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
```

---
## `tests/test_database.py`

```python
"""Tests for database.db_manager."""

import sqlite3

from database.db_manager import DatabaseManager


def test_database_creation_and_seeding(tmp_path):
    db_file = tmp_path / "test_cityvision.db"
    db = DatabaseManager(db_path=db_file)

    assert db_file.exists()

    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "stolen_vehicles" in tables
    assert "alerts" in tables

    stolen = db.get_stolen_vehicles()
    assert len(stolen) >= 10
    assert all(row["data_source"] == "SYNTHETIC_TEST_DATA" for row in stolen)


def test_duplicate_plate_prevention(tmp_path):
    db_file = tmp_path / "test_cityvision.db"
    db = DatabaseManager(db_path=db_file)

    initial_count = len(db.get_stolen_vehicles())

    # Adding a new fictional plate succeeds
    inserted = db.add_stolen_vehicle("KA 19 ZZ 9999", "car", "2024-02-10")
    assert inserted is True
    assert len(db.get_stolen_vehicles()) == initial_count + 1

    # Adding the exact same plate (even unformatted/lowercase) is prevented
    duplicate = db.add_stolen_vehicle("ka19zz9999", "car", "2024-02-10")
    assert duplicate is False
    assert len(db.get_stolen_vehicles()) == initial_count + 1


def test_stolen_vehicle_matching_and_alerts(tmp_path):
    db_file = tmp_path / "test_cityvision.db"
    db = DatabaseManager(db_path=db_file)

    # Normal vehicle (not in stolen list)
    normal_res = db.check_plate("KA 99 XX 1234", camera_id="CAM-01")
    assert normal_res["matched"] is False
    assert normal_res["status"] == "NORMAL"
    assert len(db.get_alerts()) == 0

    # Stolen vehicle (seeded record: KA 01 AB 1042) using unnormalized input
    alert_res = db.check_plate("ka01ab1042", camera_id="CAM-02")
    assert alert_res["matched"] is True
    assert alert_res["status"] == "STOLEN_ALERT"
    assert alert_res["plate_number"] == "KA 01 AB 1042"
    assert alert_res["camera_id"] == "CAM-02"
    assert alert_res["data_source"] == "SYNTHETIC_TEST_DATA"

    # Second alert on another camera
    db.check_plate("MH 12 CD 3391", camera_id="CAM-03")

    all_alerts = db.get_alerts()
    assert len(all_alerts) == 2
    assert all_alerts[0]["plate_number"] == "MH 12 CD 3391"
    assert all_alerts[1]["plate_number"] == "KA 01 AB 1042"

    cam2_alerts = db.get_alerts(camera_id="CAM-02")
    assert len(cam2_alerts) == 1
    assert cam2_alerts[0]["camera_id"] == "CAM-02"


def test_vehicle_sightings_table_and_chronological_history(tmp_path):
    db_file = tmp_path / "test_sightings.db"
    db = DatabaseManager(db_path=db_file)

    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "vehicle_sightings" in tables
    assert "missing_vehicles" in tables

    # Record sightings across CAM-01, CAM-02, CAM-03 with distinct track IDs and OCR methods
    s1 = db.record_sighting(
        plate_number="ka-01-ab-1042",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.93,
        timestamp="2026-12-09T10:00:00+00:00",
    )
    s2 = db.record_sighting(
        plate_number="KA01AB1042",
        camera_id="CAM-02",
        track_id="TRACK-0007",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        ocr_confidence=None,
        timestamp="2026-12-09T10:05:00+00:00",
    )
    s3 = db.record_sighting(
        plate_number="KA 01 AB 1042",
        camera_id="CAM-03",
        track_id="TRACK-0014",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.88,
        timestamp="2026-12-09T10:12:00+00:00",
    )

    assert s1["recorded"] is True
    assert s2["recorded"] is True
    assert s3["recorded"] is True
    assert s1["plate_number"] == "KA 01 AB 1042"
    assert s1["data_source"] == "SYNTHETIC_TEST_DATA"

    # Search using unnormalized formatting
    res = db.search_vehicle("  ka01ab1042 ")
    assert res["found"] is True
    assert res["plate_number"] == "KA 01 AB 1042"
    assert res["vehicle_type"] == "car"
    assert res["total_sightings"] == 3
    assert res["first_sighting"]["camera_id"] == "CAM-01"
    assert res["first_sighting"]["track_id"] == "TRACK-0001"
    assert res["latest_sighting"]["camera_id"] == "CAM-03"
    assert res["latest_sighting"]["track_id"] == "TRACK-0014"
    assert res["latest_camera_id"] == "CAM-03"
    assert "Indiranagar" in res["latest_camera_location"]
    assert "not the vehicle's current location" in res["location_disclaimer"].lower()

    history = db.get_vehicle_history("ka-01 ab1042")
    assert [h["camera_id"] for h in history] == ["CAM-01", "CAM-02", "CAM-03"]
    assert [h["track_id"] for h in history] == ["TRACK-0001", "TRACK-0007", "TRACK-0014"]
    assert history[0]["recognition_method"] == "easyocr"
    assert history[0]["ocr_confidence"] == 0.93
    assert history[1]["recognition_method"] == "synthetic_fallback"
    assert history[1]["ocr_confidence"] is None


def test_sighting_duplicate_prevention_and_cross_camera_preservation(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "test_dedupe.db")

    r1 = db.record_sighting(
        plate_number="MH 12 CD 3391",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T10:00:00+00:00",
        cooldown_seconds=15.0,
    )
    # Same camera within 15s cooldown -> suppressed
    r2 = db.record_sighting(
        plate_number="mh12cd3391",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T10:00:10+00:00",
        cooldown_seconds=15.0,
    )
    # Different camera within 15s -> MUST NOT be discarded
    r3 = db.record_sighting(
        plate_number="MH 12 CD 3391",
        camera_id="CAM-02",
        track_id="TRACK-0009",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.91,
        timestamp="2026-12-09T10:00:10+00:00",
        cooldown_seconds=15.0,
    )
    # Same camera after cooldown expires -> recorded
    r4 = db.record_sighting(
        plate_number="MH 12 CD 3391",
        camera_id="CAM-01",
        track_id="TRACK-0012",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T10:00:20+00:00",
        cooldown_seconds=15.0,
    )

    assert r1["recorded"] is True
    assert r2["recorded"] is False and r2["suppressed"] is True
    assert r3["recorded"] is True
    assert r4["recorded"] is True

    history = db.get_vehicle_history("MH 12 CD 3391")
    assert len(history) == 3
    assert [h["camera_id"] for h in history] == ["CAM-01", "CAM-02", "CAM-01"]


def test_sighting_persistence_across_reconnection_and_unknown_search(tmp_path):
    db_file = tmp_path / "persist.db"
    db1 = DatabaseManager(db_path=db_file)
    db1.record_sighting(
        plate_number="TN 09 GH 6128",
        camera_id="CAM-01",
        track_id="TRACK-0003",
        vehicle_type="bus",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T09:00:00+00:00",
    )
    del db1

    # Reconnect a new DatabaseManager instance to the same SQLite file
    db2 = DatabaseManager(db_path=db_file)
    found = db2.search_vehicle("tn09gh6128")
    assert found["found"] is True
    assert found["total_sightings"] == 1
    assert found["latest_camera_id"] == "CAM-01"
    assert found["vehicle_type"] == "bus"

    # Unknown registration number returns clean empty search result
    unknown = db2.search_vehicle("KA 99 ZZ 0001")
    assert unknown["found"] is False
    assert unknown["plate_number"] == "KA 99 ZZ 0001"
    assert unknown["total_sightings"] == 0
    assert unknown["first_sighting"] is None
    assert unknown["latest_sighting"] is None
    assert unknown["latest_camera_id"] is None
    assert unknown["latest_camera_location"] is None
    assert unknown["sightings"] == []


def test_missing_vehicle_reporting_and_history(tmp_path):
    db_file = tmp_path / "missing.db"
    db = DatabaseManager(db_path=db_file)
    initial_stolen_count = len(db.get_stolen_vehicles())

    db.record_sighting(
        plate_number="KL 07 UV 5562",
        camera_id="CAM-01",
        track_id="TRACK-0002",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T08:00:00+00:00",
    )
    db.record_sighting(
        plate_number="KL 07 UV 5562",
        camera_id="CAM-03",
        track_id="TRACK-0008",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.95,
        timestamp="2026-12-09T08:15:00+00:00",
    )

    report = db.report_missing_vehicle("kl07uv5562", notes="Synthetic test missing report")
    assert report["plate_number"] == "KL 07 UV 5562"
    assert report["status"] == "MISSING"
    assert report["vehicle_type"] == "car"
    assert report["newly_reported"] is True
    assert report["data_source"] == "SYNTHETIC_TEST_DATA"

    # Does not pollute stolen_vehicles watchlist
    assert len(db.get_stolen_vehicles()) == initial_stolen_count

    search_res = db.search_vehicle("KL 07 UV 5562")
    assert search_res["reported_missing"] is True
    assert search_res["total_sightings"] == 2
    assert search_res["latest_camera_id"] == "CAM-03"
    assert "not the vehicle's current location" in search_res["location_disclaimer"].lower()


def test_permanent_vehicle_identity_and_consistent_type_across_cameras(tmp_path):
    db_file = tmp_path / "perm_identity.db"
    db = DatabaseManager(db_path=db_file)

    # First sighting on CAM-01 establishes permanent vehicle ID and type='car'
    s1 = db.record_sighting(
        plate_number="KA 46 QF 9829",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.91,
        timestamp="2026-12-09T12:00:00+00:00",
        is_ground_truth=True,
    )
    # Second sighting on CAM-02 has a conflicting heuristic classification ('bike') and different track ID
    s2 = db.record_sighting(
        plate_number="ka-46-qf9829",
        camera_id="CAM-02",
        track_id="TRACK-0018",
        vehicle_type="bike",
        recognition_method="synthetic_fallback",
        ocr_confidence=None,
        timestamp="2026-12-09T12:03:00+00:00",
        is_ground_truth=False,
    )
    # Third sighting on CAM-03 also has a conflicting heuristic classification ('auto_rickshaw')
    s3 = db.record_sighting(
        plate_number="KA46QF9829",
        camera_id="CAM-03",
        track_id="TRACK-0004",
        vehicle_type="auto_rickshaw",
        recognition_method="easyocr",
        ocr_confidence=0.87,
        timestamp="2026-12-09T12:07:00+00:00",
        is_ground_truth=False,
    )

    # Different registration number gets a distinct permanent vehicle ID
    other = db.record_sighting(
        plate_number="MH 11 YN 0035",
        camera_id="CAM-01",
        track_id="TRACK-0002",
        vehicle_type="bike",
        recognition_method="easyocr",
        ocr_confidence=0.95,
        timestamp="2026-12-09T12:01:00+00:00",
        is_ground_truth=True,
    )

    assert s1["permanent_vehicle_id"] is not None
    assert s1["permanent_vehicle_id"] == s2["permanent_vehicle_id"] == s3["permanent_vehicle_id"]
    assert other["permanent_vehicle_id"] != s1["permanent_vehicle_id"]
    assert s1["vehicle_type"] == s2["vehicle_type"] == s3["vehicle_type"] == "car"

    # Reconnect and verify persistence + consistent search result
    db_reconnected = DatabaseManager(db_path=db_file)
    res = db_reconnected.search_vehicle("ka46qf9829")
    assert res["permanent_vehicle_id"] == s1["permanent_vehicle_id"]
    assert res["vehicle_type"] == "car"
    assert res["total_sightings"] == 3
    assert [row["camera_id"] for row in res["sightings"]] == ["CAM-01", "CAM-02", "CAM-03"]
    assert [row["track_id"] for row in res["sightings"]] == ["TRACK-0001", "TRACK-0018", "TRACK-0004"]
    assert all(row["permanent_vehicle_id"] == s1["permanent_vehicle_id"] for row in res["sightings"])
    assert all(row["vehicle_type"] == "car" for row in res["sightings"])


def test_safe_migration_preserves_existing_records_and_backfills_ids(tmp_path):
    legacy_db = tmp_path / "legacy_cityvision.db"
    # Simulate an older schema before `vehicles` table & `permanent_vehicle_id` column existed
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE stolen_vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT NOT NULL UNIQUE,
                vehicle_type TEXT NOT NULL,
                registration_date TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'STOLEN',
                data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                alert_status TEXT NOT NULL DEFAULT 'ACTIVE',
                data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE vehicle_sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                camera_location TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                track_id TEXT NOT NULL,
                vehicle_type TEXT NOT NULL,
                ocr_confidence REAL,
                recognition_method TEXT NOT NULL,
                data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
            )
            """
        )
        conn.execute(
            "INSERT INTO alerts (plate_number, camera_id, timestamp) VALUES (?, ?, ?)",
            ("KL 11 ZN 7416", "CAM-01", "2026-12-09T09:00:00+00:00"),
        )
        conn.execute(
            """
            INSERT INTO vehicle_sightings (
                plate_number, camera_id, camera_location, timestamp, track_id,
                vehicle_type, ocr_confidence, recognition_method
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "KL 11 ZN 7416",
                "CAM-01",
                "MG Road Junction (Central Business District)",
                "2026-12-09T09:00:00+00:00",
                "TRACK-0002",
                "car",  # legacy misclassified type; stolen_vehicles says 'truck'
                None,
                "synthetic_fallback",
            ),
        )
        conn.execute(
            """
            INSERT INTO vehicle_sightings (
                plate_number, camera_id, camera_location, timestamp, track_id,
                vehicle_type, ocr_confidence, recognition_method
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "KL 11 ZN 7416",
                "CAM-02",
                "Silk Board Flyover (South Ring Corridor)",
                "2026-12-09T09:05:00+00:00",
                "TRACK-0009",
                "bike",
                0.89,
                "easyocr",
            ),
        )
        conn.commit()

    # Opening DatabaseManager runs safe migration + backfill without deleting records
    db = DatabaseManager(db_path=legacy_db)
    assert len(db.get_alerts()) == 1
    assert len(db.get_stolen_vehicles()) >= 12

    res = db.search_vehicle("KL 11 ZN 7416")
    assert res["permanent_vehicle_id"] is not None
    assert res["total_sightings"] == 2
    assert res["vehicle_type"] == "truck"
    assert all(row["permanent_vehicle_id"] == res["permanent_vehicle_id"] for row in res["sightings"])
    assert all(row["vehicle_type"] == "truck" for row in res["sightings"])
```

---
## `tests/test_plate_generator.py`

```python
"""Tests for simulator.plate_generator."""

import pytest

from simulator.plate_generator import (
    SUPPORTED_STATES,
    PlateGenerator,
    generate_plate,
    normalize_plate,
    validate_plate,
)


def test_generate_plate_valid_format_all_states():
    for state in SUPPORTED_STATES:
        plate = generate_plate(state=state)
        assert plate.startswith(f"{state} ")
        assert validate_plate(plate) is True


def test_generate_plate_invalid_state_raises():
    with pytest.raises(ValueError):
        generate_plate(state="DL")


def test_plate_generator_uniqueness():
    gen = PlateGenerator(seed=42)
    plates = [gen.generate() for _ in range(500)]
    assert len(plates) == 500
    assert len(set(plates)) == 500
    assert gen.issued_count == 500
    assert all(validate_plate(p) for p in plates)


def test_validate_and_normalize_plate():
    assert normalize_plate("ka-05-mj-4821") == "KA 05 MJ 4821"
    assert normalize_plate("mh12ab1234") == "MH 12 AB 1234"
    assert normalize_plate("  ka_01.ab  1042 ") == "KA 01 AB 1042"
    assert validate_plate("TN 09 GH 6128") is True
    assert validate_plate("kl07uv5562") is True

    # Invalid cases
    assert validate_plate("") is False
    assert validate_plate("DL 01 AB 1234") is False  # Unsupported state
    assert validate_plate("KA 00 AB 1234") is False  # Invalid RTO 00
    assert validate_plate("KA 01 AB 0000") is False  # Invalid number 0000
    assert validate_plate("KA 01 123 1234") is False
```

---
## `tests/test_traffic_sim.py`

```python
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
```

---
## `tests/test_vision.py`

```python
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
```

---
## `vision/__init__.py`

```python
"""Computer vision detection, tracking, ANPR, and analytics package."""
```

---
## `vision/anpr.py`

```python
"""Automatic Number Plate Recognition (ANPR) and stolen-vehicle alert integration.

Uses OpenCV preprocessing and EasyOCR when available, with an explicitly
labelled synthetic fallback mode when small rendered plates cannot be read
or OCR is disabled/unavailable.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import cv2
import numpy as np

import config
from database.db_manager import DatabaseManager
from simulator.plate_generator import normalize_plate, validate_plate

try:
    import easyocr  # type: ignore
except ImportError:
    easyocr = None  # type: ignore


def preprocess_plate_image(plate_crop: np.ndarray, scale: int = 3) -> np.ndarray:
    """Prepare a plate crop for OCR (grayscale, resize, Otsu threshold)."""
    if plate_crop is None or not isinstance(plate_crop, np.ndarray) or plate_crop.size == 0:
        return np.zeros((0, 0), dtype=np.uint8)

    if plate_crop.ndim == 3:
        gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_crop.copy()

    if scale > 1:
        gray = cv2.resize(
            gray,
            (gray.shape[1] * scale, gray.shape[0] * scale),
            interpolation=cv2.INTER_CUBIC,
        )

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def extract_plate_crop(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    plate_width: int = 112,
    plate_height: int = 24,
) -> np.ndarray:
    """Crop the expected plate region just below a detected vehicle bounding box."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)

    frame_h, frame_w = frame.shape[:2]
    x, y, w, h = bbox
    cx = x + w // 2

    px1 = max(0, cx - plate_width // 2)
    px2 = min(frame_w, px1 + plate_width)
    py1 = max(0, min(frame_h, y + h))
    py2 = min(frame_h, py1 + plate_height)

    if px2 <= px1 or py2 <= py1:
        return np.zeros((0, 0, 3), dtype=np.uint8)

    return frame[py1:py2, px1:px2].copy()


class ANPRProcessor:
    """Reads plates from image crops via EasyOCR or explicit synthetic fallback."""

    def __init__(
        self,
        enable_ocr: bool = True,
        allow_synthetic_fallback: bool = True,
        reader: Optional[Any] = None,
    ) -> None:
        self.enable_ocr = enable_ocr
        self.allow_synthetic_fallback = allow_synthetic_fallback
        self._reader = reader
        self._ocr_init_failed = False

    @property
    def ocr_available(self) -> bool:
        """Return True if EasyOCR is importable and enabled."""
        return self.enable_ocr and (easyocr is not None or self._reader is not None) and not self._ocr_init_failed

    def _get_reader(self) -> Optional[Any]:
        if not self.enable_ocr or self._ocr_init_failed:
            return None
        if self._reader is not None:
            return self._reader
        if easyocr is None:
            return None
        try:
            self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            return self._reader
        except Exception:
            self._ocr_init_failed = True
            return None

    def recognize_plate(
        self,
        plate_crop: np.ndarray,
        simulated_plate: Optional[str] = None,
    ) -> dict[str, Any]:
        """Attempt OCR on *plate_crop*, falling back only if explicitly allowed."""
        preprocessed = preprocess_plate_image(plate_crop)

        if preprocessed.size > 0:
            reader = self._get_reader()
            if reader is not None:
                try:
                    results = reader.readtext(
                        preprocessed,
                        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
                    )
                    if results:
                        raw_text = " ".join(str(item[1]) for item in results).strip()
                        confidences = [float(item[2]) for item in results if len(item) >= 3]
                        avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else None
                        normalized = normalize_plate(raw_text)
                        if validate_plate(normalized):
                            return {
                                "plate_number": normalized,
                                "confidence": avg_conf,
                                "status": "RECOGNIZED",
                                "recognition_method": "easyocr",
                                "is_synthetic_fallback": False,
                            }
                except Exception:
                    pass

        # Explicit, clearly labelled synthetic fallback (never claimed as OCR).
        if self.allow_synthetic_fallback and simulated_plate:
            normalized_sim = normalize_plate(simulated_plate)
            if validate_plate(normalized_sim):
                return {
                    "plate_number": normalized_sim,
                    "confidence": None,
                    "status": "SIMULATED_FALLBACK",
                    "recognition_method": "synthetic_fallback",
                    "is_synthetic_fallback": True,
                }

        return {
            "plate_number": None,
            "confidence": None,
            "status": "UNREADABLE",
            "recognition_method": "ocr_unavailable" if not self.ocr_available else "none",
            "is_synthetic_fallback": False,
        }


class ANPRPipeline:
    """Combines ANPR recognition, sighting logging, stolen lookup, and cooldowns."""

    def __init__(
        self,
        db_manager: DatabaseManager,
        anpr: Optional[ANPRProcessor] = None,
        alert_cooldown_seconds: float = 30.0,
        sighting_cooldown_seconds: Optional[float] = None,
    ) -> None:
        self.db_manager = db_manager
        self.anpr = anpr or ANPRProcessor()
        self.alert_cooldown_seconds = max(0.0, float(alert_cooldown_seconds))
        self.sighting_cooldown_seconds = max(
            0.0,
            float(
                config.SIGHTING_COOLDOWN_SECONDS
                if sighting_cooldown_seconds is None
                else sighting_cooldown_seconds
            ),
        )
        self._last_alert_time: dict[tuple[str, str], float] = {}
        self._last_sighting_time: dict[tuple[str, str], float] = {}

    def _is_in_cooldown(self, camera_id: str, plate_number: str, now: float) -> bool:
        key = (camera_id, plate_number)
        last = self._last_alert_time.get(key)
        if last is None:
            return False
        return (now - last) < self.alert_cooldown_seconds

    def _is_sighting_in_cooldown(self, camera_id: str, plate_number: str, now: float) -> bool:
        if self.sighting_cooldown_seconds <= 0.0:
            return False
        key = (camera_id, plate_number)
        last = self._last_sighting_time.get(key)
        if last is None:
            return False
        return (now - last) < self.sighting_cooldown_seconds

    def process_camera_tracks(
        self,
        camera_id: str,
        frame: np.ndarray,
        tracks: list[dict[str, Any]],
        simulated_plates: Optional[dict[str, str]] = None,
        now: Optional[float] = None,
        ground_truth_types: Optional[dict[str, str]] = None,
    ) -> list[dict[str, Any]]:
        """Process tracked vehicles on *camera_id* for plates, sightings, and alerts."""
        current_time = now if now is not None else time.monotonic()
        camera_location = config.get_camera_location(camera_id)
        results: list[dict[str, Any]] = []

        for trk in tracks:
            track_id = trk["track_id"]
            vehicle_type = str(trk.get("vehicle_type") or "unknown")
            bbox = trk.get("bbox")
            crop = (
                extract_plate_crop(frame, bbox)
                if bbox is not None
                else np.zeros((0, 0, 3), dtype=np.uint8)
            )
            sim_plate = simulated_plates.get(track_id) if simulated_plates else None
            rec = self.anpr.recognize_plate(crop, simulated_plate=sim_plate)

            plate_number = rec["plate_number"]
            alert_status = "UNREADABLE"
            alert_suppressed = False
            alert_id = None
            sighting_recorded = False
            sighting_suppressed = False
            sighting_id = None
            permanent_vehicle_id = None

            if plate_number is not None:
                gt_type = ground_truth_types.get(plate_number) if ground_truth_types else None
                effective_type = gt_type or vehicle_type
                is_gt = gt_type is not None

                if self._is_sighting_in_cooldown(camera_id, plate_number, current_time):
                    sighting_suppressed = True
                    existing_veh = self.db_manager.get_vehicle(plate_number)
                    if existing_veh is not None:
                        permanent_vehicle_id = existing_veh["permanent_vehicle_id"]
                        vehicle_type = existing_veh["vehicle_type"]
                else:
                    sighting_res = self.db_manager.record_sighting(
                        plate_number=plate_number,
                        camera_id=camera_id,
                        camera_location=camera_location,
                        track_id=track_id,
                        vehicle_type=effective_type,
                        recognition_method=rec["recognition_method"],
                        ocr_confidence=rec["confidence"],
                        data_source="SYNTHETIC_TEST_DATA",
                        is_ground_truth=is_gt,
                    )
                    sighting_recorded = bool(sighting_res.get("recorded"))
                    sighting_suppressed = bool(sighting_res.get("suppressed"))
                    sighting_id = sighting_res.get("sighting_id")
                    permanent_vehicle_id = sighting_res.get("permanent_vehicle_id")
                    vehicle_type = sighting_res.get("vehicle_type", effective_type)
                    if sighting_recorded:
                        self._last_sighting_time[(camera_id, plate_number)] = current_time

                if self._is_in_cooldown(camera_id, plate_number, current_time):
                    # Still check if it's stolen without creating a duplicate alert row.
                    is_stolen = any(
                        sv["plate_number"] == plate_number
                        for sv in self.db_manager.get_stolen_vehicles()
                    )
                    alert_status = "STOLEN_ALERT" if is_stolen else "NORMAL"
                    alert_suppressed = is_stolen
                else:
                    db_res = self.db_manager.check_plate(plate_number, camera_id)
                    alert_status = db_res["status"]
                    alert_id = db_res.get("alert_id")
                    if db_res["matched"]:
                        self._last_alert_time[(camera_id, plate_number)] = current_time

            results.append(
                {
                    "camera_id": camera_id,
                    "camera_location": camera_location,
                    "track_id": track_id,
                    "permanent_vehicle_id": permanent_vehicle_id,
                    "vehicle_type": vehicle_type,
                    "plate_number": plate_number,
                    "recognition_status": rec["status"],
                    "recognition_method": rec["recognition_method"],
                    "confidence": rec["confidence"],
                    "is_synthetic_fallback": rec["is_synthetic_fallback"],
                    "sighting_recorded": sighting_recorded,
                    "sighting_suppressed": sighting_suppressed,
                    "sighting_id": sighting_id,
                    "alert_status": alert_status,
                    "alert_id": alert_id,
                    "alert_suppressed": alert_suppressed,
                    "data_source": "SYNTHETIC_TEST_DATA",
                }
            )

        return results
```

---
## `vision/detector.py`

```python
"""OpenCV-based vehicle detector for synthetic traffic camera frames.

Operates strictly on rendered BGR image frames using HSV colour segmentation
and contour analysis—never reading simulator ground-truth vehicle lists.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

# Known BGR colour and bounding-box profiles for simulated vehicle categories.
CATEGORY_PROFILES: dict[str, dict[str, Any]] = {
    "car": {"bgr": (215, 130, 45), "size": (76, 36)},
    "bike": {"bgr": (210, 195, 50), "size": (44, 22)},
    "bus": {"bgr": (55, 110, 235), "size": (126, 44)},
    "truck": {"bgr": (165, 85, 145), "size": (112, 42)},
    "auto_rickshaw": {"bgr": (45, 195, 225), "size": (58, 30)},
}


class VehicleDetector:
    """Detects and classifies vehicles in synthetic camera frames via OpenCV."""

    def __init__(
        self,
        roi_top: int = 68,
        roi_bottom_margin: int = 28,
        min_area: float = 420.0,
        max_area: float = 12000.0,
    ) -> None:
        self.roi_top = roi_top
        self.roi_bottom_margin = roi_bottom_margin
        self.min_area = min_area
        self.max_area = max_area

    @staticmethod
    def _is_valid_frame(frame: Any) -> bool:
        """Return True if *frame* is a non-empty 3-channel BGR image."""
        return (
            isinstance(frame, np.ndarray)
            and frame.size > 0
            and frame.ndim == 3
            and frame.shape[2] == 3
        )

    @staticmethod
    def _classify_region(
        frame: np.ndarray,
        mask: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> str:
        """Classify a detected contour using its dominant body colour and size."""
        x, y, w, h = bbox
        roi_bgr = frame[y : y + h, x : x + w]
        roi_mask = mask[y : y + h, x : x + w]

        masked_pixels = roi_bgr[roi_mask > 0]
        if len(masked_pixels) > 0:
            mean_bgr = np.median(masked_pixels, axis=0)
        else:
            mean_bgr = np.mean(roi_bgr, axis=(0, 1))

        best_type = "car"
        best_score = float("inf")
        for vtype, profile in CATEGORY_PROFILES.items():
            target_bgr = np.array(profile["bgr"], dtype=np.float32)
            color_dist = float(np.linalg.norm(mean_bgr - target_bgr))
            tw, th = profile["size"]
            size_dist = math.hypot(w - tw, h - th) * 1.5
            score = color_dist + size_dist
            if score < best_score:
                best_score = score
                best_type = vtype

        return best_type

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Detect vehicles in a BGR frame and return bounding boxes & centroids."""
        if not self._is_valid_frame(frame):
            return []

        height, width = frame.shape[:2]
        y_start = min(self.roi_top, height)
        y_end = max(y_start, height - self.roi_bottom_margin)
        if y_end <= y_start:
            return []

        # Restrict processing to the road area (excludes top HUD and bottom verge).
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat_mask = cv2.inRange(hsv, (0, 55, 60), (180, 255, 255))

        roi_mask = np.zeros((height, width), dtype=np.uint8)
        roi_mask[y_start:y_end, :] = sat_mask[y_start:y_end, :]

        # Morphological closing merges vehicle body parts split by windshields;
        # opening removes small specks.
        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned = cv2.morphologyEx(roi_mask, cv2.MORPH_CLOSE, close_kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, open_kernel)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[dict[str, Any]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            # Filter out thin road markings (e.g., center yellow divider) and tiny noise.
            if w < 26 or h < 14 or w > 220 or h > 90:
                continue

            cx = int(x + w / 2)
            cy = int(y + h / 2)
            vtype = self._classify_region(frame, cleaned, (x, y, w, h))

            detections.append(
                {
                    "bbox": (int(x), int(y), int(w), int(h)),
                    "centroid": (cx, cy),
                    "vehicle_type": vtype,
                    "area": float(area),
                }
            )

        detections.sort(key=lambda d: (d["centroid"][1], d["centroid"][0]))
        return detections
```

---
## `vision/tracker.py`

```python
"""Centroid-based multi-object tracker and frame processing integration.

Assigns independent tracking IDs (TRACK-0001, ...) solely from visual
detections without reading simulator ground-truth vehicle IDs.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import numpy as np

import config
from vision.detector import VehicleDetector


class CentroidTracker:
    """Tracks detected vehicles across frames using centroid proximity."""

    def __init__(self, max_disappeared: int = 6, max_distance: float = 65.0) -> None:
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self._next_id = 1
        self.tracks: dict[str, dict[str, Any]] = {}

    def _register(self, detection: dict[str, Any]) -> str:
        track_id = f"TRACK-{self._next_id:04d}"
        self._next_id += 1
        self.tracks[track_id] = {
            "track_id": track_id,
            "centroid": detection["centroid"],
            "bbox": detection["bbox"],
            "vehicle_type": detection["vehicle_type"],
            "disappeared": 0,
        }
        return track_id

    def _deregister(self, track_id: str) -> None:
        self.tracks.pop(track_id, None)

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Match *detections* to existing tracks and return active visible tracks."""
        if not detections:
            for track_id in list(self.tracks.keys()):
                self.tracks[track_id]["disappeared"] += 1
                if self.tracks[track_id]["disappeared"] > self.max_disappeared:
                    self._deregister(track_id)
            return []

        if not self.tracks:
            visible: list[dict[str, Any]] = []
            for det in detections:
                tid = self._register(det)
                visible.append(dict(self.tracks[tid]))
            return visible

        track_ids = list(self.tracks.keys())
        # Compute all (distance, track_idx, det_idx) pairs and match greedily by nearest.
        pairs: list[tuple[float, int, int]] = []
        for t_idx, tid in enumerate(track_ids):
            tx, ty = self.tracks[tid]["centroid"]
            for d_idx, det in enumerate(detections):
                dx, dy = det["centroid"]
                dist = math.hypot(tx - dx, ty - dy)
                if dist <= self.max_distance:
                    pairs.append((dist, t_idx, d_idx))

        pairs.sort(key=lambda item: item[0])

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        visible_tracks: list[dict[str, Any]] = []

        for _, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

            tid = track_ids[t_idx]
            det = detections[d_idx]
            self.tracks[tid]["centroid"] = det["centroid"]
            self.tracks[tid]["bbox"] = det["bbox"]
            self.tracks[tid]["vehicle_type"] = det["vehicle_type"]
            self.tracks[tid]["disappeared"] = 0
            visible_tracks.append(dict(self.tracks[tid]))

        # Age unmatched existing tracks and prune expired ones.
        for t_idx, tid in enumerate(track_ids):
            if t_idx not in matched_tracks:
                self.tracks[tid]["disappeared"] += 1
                if self.tracks[tid]["disappeared"] > self.max_disappeared:
                    self._deregister(tid)

        # Register unmatched detections as new tracks.
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                tid = self._register(det)
                visible_tracks.append(dict(self.tracks[tid]))

        return visible_tracks


def _rect_overlap_area(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> int:
    """Return intersection area in pixels between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _clamp_rect(
    x1: int,
    y1: int,
    w: int,
    h: int,
    frame_w: int,
    frame_h: int,
    hud_top: int = 52,
) -> tuple[int, int, int, int]:
    """Clamp a label rectangle cleanly inside the usable camera frame."""
    rx1 = max(4, min(max(4, frame_w - w - 4), x1))
    ry1 = max(hud_top, min(max(hud_top, frame_h - h - 4), y1))
    return (rx1, ry1, rx1 + w, ry1 + h)


def _place_pill(
    bbox: tuple[int, int, int, int],
    pill_w: int,
    pill_h: int,
    occupied: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    hud_top: int = 52,
) -> tuple[int, int, int, int]:
    """Find a non-overlapping position for a label pill near *bbox*."""
    x, y, w, h = bbox
    cx = x + w // 2
    cy = y + h // 2

    raw_candidates = [
        # Prefer open horizontal lane space beside the vehicle first
        (x + w + 8, cy - pill_h // 2),
        (x - pill_w - 8, cy - pill_h // 2),
        # Staggered vertical offsets beside the vehicle
        (x + w + 8, y - 4),
        (x - pill_w - 8, y - 4),
        (x + w + 8, y + h - pill_h + 4),
        (x - pill_w - 8, y + h - pill_h + 4),
        # Clear vertical bands (top verge above VEH label, bottom verge below plate)
        (cx - pill_w // 2, y - 19 - pill_h - 3),
        (x, y - 19 - pill_h - 3),
        (cx - pill_w // 2, y + h + 23),
        (x, y + h + 23),
        # Wider horizontal shifts in case an adjacent car occupies the immediate side
        (x + w + 26, cy - pill_h // 2),
        (x - pill_w - 26, cy - pill_h // 2),
        (x + w + 8, y - pill_h - 8),
        (x - pill_w - 8, y - pill_h - 8),
    ]

    # Fine grid fallback around the vehicle if immediate slots all collide
    for dy in (-52, -36, -20, 0, 20, 36, 52, 68):
        for dx in (-pill_w - 24, -pill_w // 2, 0, w // 2, w + 12, w + 48, w + 84):
            raw_candidates.append((x + dx, y + dy))

    best_rect: Optional[tuple[int, int, int, int]] = None
    best_cost = float("inf")

    for px, py in raw_candidates:
        rect = _clamp_rect(px, py, pill_w, pill_h, frame_w, frame_h, hud_top=hud_top)
        overlap = sum(_rect_overlap_area(rect, obs) for obs in occupied)
        if overlap == 0:
            return rect
        # Tie-break by proximity to vehicle centroid so displaced labels stay close
        rcx = (rect[0] + rect[2]) // 2
        rcy = (rect[1] + rect[3]) // 2
        dist_penalty = abs(rcx - cx) + abs(rcy - cy)
        cost = overlap * 100.0 + dist_penalty
        if cost < best_cost:
            best_cost = cost
            best_rect = rect

    assert best_rect is not None
    return best_rect


def _draw_connector_line(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    pill_rect: tuple[int, int, int, int],
    color: tuple[int, int, int],
) -> None:
    """Draw a subtle leader line connecting *pill_rect* to *bbox* when separated."""
    bx, by, bw, bh = bbox
    rx1, ry1, rx2, ry2 = pill_rect

    # Nearest point on pill to bbox center
    bcx, bcy = bx + bw // 2, by + bh // 2
    px = max(rx1, min(rx2, bcx))
    py = max(ry1, min(ry2, bcy))

    # Nearest point on bbox to that pill point
    qx = max(bx, min(bx + bw, px))
    qy = max(by, min(by + bh, py))

    if math.hypot(px - qx, py - qy) > 4:
        cv2.line(frame, (px, py), (qx, qy), color, 1, cv2.LINE_AA)


def annotate_tracks(
    frame: np.ndarray,
    tracks: list[dict[str, Any]],
    track_alerts: Optional[dict[str, dict[str, Any]]] = None,
) -> np.ndarray:
    """Draw non-overlapping vehicle boxes, track pills, and stolen-vehicle alerts."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)

    annotated = frame.copy()
    frame_h, frame_w = annotated.shape[:2]
    alerts_map = track_alerts or {}

    # Seed collision obstacles: vehicle bodies, plate bands below, and simulator VEH strips above.
    occupied: list[tuple[int, int, int, int]] = []
    for trk in tracks:
        x, y, w, h = trk["bbox"]
        cx, _ = trk["centroid"]
        occupied.append((x - 2, y - 2, x + w + 2, y + h + 2))
        occupied.append(
            (
                max(0, cx - 56),
                min(frame_h, y + h + 1),
                min(frame_w, cx + 56),
                min(frame_h, y + h + 21),
            )
        )
        occupied.append(
            (
                max(0, x - 2),
                max(50, y - 19),
                min(frame_w, x + 106),
                max(50, y - 1),
            )
        )

    stolen_tracks = [t for t in tracks if t["track_id"] in alerts_map]
    normal_tracks = [t for t in tracks if t["track_id"] not in alerts_map]

    # Place stolen alert badges first so they always secure the clearest positions.
    placed_stolen: list[tuple[dict[str, Any], dict[str, Any], tuple[int, int, int, int]]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX

    for trk in stolen_tracks:
        alert_info = alerts_map[trk["track_id"]]
        plate = str(alert_info.get("plate_number") or "UNKNOWN")
        line1 = f"STOLEN: {plate}"
        line2 = f"{trk['track_id']} ({trk['vehicle_type'].upper()})"
        (w1, h1), _ = cv2.getTextSize(line1, font, 0.37, 1)
        (w2, h2), _ = cv2.getTextSize(line2, font, 0.32, 1)
        pill_w = max(w1, w2) + 12
        pill_h = h1 + h2 + 14

        rect = _place_pill(trk["bbox"], pill_w, pill_h, occupied, frame_w, frame_h)
        occupied.append((rect[0] - 4, rect[1] - 4, rect[2] + 4, rect[3] + 4))
        placed_stolen.append((trk, alert_info, rect))

    placed_normal: list[tuple[dict[str, Any], str, tuple[int, int, int, int]]] = []
    for trk in normal_tracks:
        label = f"{trk['track_id']} ({trk['vehicle_type']})"
        (tw, th), _ = cv2.getTextSize(label, font, 0.35, 1)
        pill_w = tw + 10
        pill_h = th + 8

        rect = _place_pill(trk["bbox"], pill_w, pill_h, occupied, frame_w, frame_h)
        occupied.append((rect[0] - 3, rect[1] - 3, rect[2] + 3, rect[3] + 3))
        placed_normal.append((trk, label, rect))

    # Draw normal detections first
    norm_color = (120, 235, 70)
    for trk, label, rect in placed_normal:
        x, y, w, h = trk["bbox"]
        cx, cy = trk["centroid"]
        rx1, ry1, rx2, ry2 = rect

        cv2.rectangle(annotated, (x, y), (x + w, y + h), norm_color, 2)
        cv2.circle(annotated, (cx, cy), 3, (0, 235, 255), -1)
        _draw_connector_line(annotated, trk["bbox"], rect, (90, 185, 65))

        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (18, 30, 24), -1)
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), norm_color, 1)
        cv2.putText(
            annotated,
            label,
            (rx1 + 5, ry2 - 5),
            font,
            0.35,
            (225, 255, 230),
            1,
            cv2.LINE_AA,
        )

    # Draw stolen-vehicle alerts on top with high-contrast visual distinction
    for trk, alert_info, rect in placed_stolen:
        x, y, w, h = trk["bbox"]
        cx, cy = trk["centroid"]
        rx1, ry1, rx2, ry2 = rect

        # Translucent red fill inside bbox so stolen vehicle stands out immediately
        bx1, by1 = max(0, x), max(0, y)
        bx2, by2 = min(frame_w, x + w), min(frame_h, y + h)
        if bx2 > bx1 and by2 > by1:
            roi = annotated[by1:by2, bx1:bx2]
            tint = np.full_like(roi, (30, 30, 235))
            cv2.addWeighted(tint, 0.24, roi, 0.76, 0, dst=roi)

        # Double crimson/coral border frame
        cv2.rectangle(
            annotated,
            (max(0, x - 3), max(0, y - 3)),
            (min(frame_w - 1, x + w + 3), min(frame_h - 1, y + h + 3)),
            (110, 130, 255),
            1,
        )
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 40, 255), 3)
        cv2.circle(annotated, (cx, cy), 4, (60, 180, 255), -1)
        _draw_connector_line(annotated, trk["bbox"], rect, (80, 95, 255))

        plate = str(alert_info.get("plate_number") or "UNKNOWN")
        line1 = f"STOLEN: {plate}"
        line2 = f"{trk['track_id']} ({trk['vehicle_type'].upper()})"
        (_, h1), _ = cv2.getTextSize(line1, font, 0.37, 1)
        header_bottom = ry1 + h1 + 7

        cv2.rectangle(annotated, (rx1, ry1), (rx2, header_bottom), (35, 35, 215), -1)
        cv2.rectangle(annotated, (rx1, header_bottom), (rx2, ry2), (24, 20, 68), -1)
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (130, 140, 255), 1)
        cv2.putText(
            annotated,
            line1,
            (rx1 + 6, ry1 + h1 + 3),
            font,
            0.37,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            line2,
            (rx1 + 6, ry2 - 4),
            font,
            0.32,
            (215, 220, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated


def process_frame(
    frame: np.ndarray,
    detector: VehicleDetector,
    tracker: CentroidTracker,
    track_alerts: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Detect and track vehicles on *frame*, returning an annotated copy."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        tracks = tracker.update([])
        return {
            "frame": np.zeros((0, 0, 3), dtype=np.uint8),
            "detections": [],
            "tracks": tracks,
            "vehicle_count": 0,
        }

    detections = detector.detect(frame)
    tracks = tracker.update(detections)
    annotated = annotate_tracks(frame, tracks, track_alerts=track_alerts)

    return {
        "frame": annotated,
        "detections": detections,
        "tracks": tracks,
        "vehicle_count": len(tracks),
    }


class MultiCameraVision:
    """Manages independent detection and tracking pipelines per camera."""

    def __init__(
        self,
        camera_ids: Optional[list[str]] = None,
        detector: Optional[VehicleDetector] = None,
        max_disappeared: int = 6,
        max_distance: float = 65.0,
    ) -> None:
        self.detector = detector or VehicleDetector()
        ids = camera_ids or list(config.CAMERAS.keys())
        self.trackers: dict[str, CentroidTracker] = {
            cam_id: CentroidTracker(
                max_disappeared=max_disappeared,
                max_distance=max_distance,
            )
            for cam_id in ids
        }

    def process_camera_frame(self, camera_id: str, frame: np.ndarray) -> dict[str, Any]:
        """Run detection and tracking for a specific camera's frame."""
        if camera_id not in self.trackers:
            raise KeyError(
                f"Unknown camera_id '{camera_id}'. Expected one of {list(self.trackers)}."
            )
        return process_frame(frame, self.detector, self.trackers[camera_id])
```

