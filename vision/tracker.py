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
