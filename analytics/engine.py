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
