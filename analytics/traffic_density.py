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
