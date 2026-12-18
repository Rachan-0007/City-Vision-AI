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
