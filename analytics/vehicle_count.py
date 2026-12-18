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
