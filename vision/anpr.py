"""Automatic Number Plate Recognition (ANPR) and stolen-vehicle alert integration.

Uses OpenCV preprocessing and EasyOCR when available, with an explicitly
labelled synthetic fallback mode when small rendered plates cannot be read
or OCR is disabled/unavailable.
"""

from __future__ import annotations

import importlib.util
import threading
import time
from typing import Any, Optional

import cv2
import numpy as np

import config
from database.db_manager import DatabaseManager
from simulator.plate_generator import normalize_plate, validate_plate

_easyocr_module: Optional[Any] = None
_easyocr_import_failed = False
_easyocr_lock = threading.Lock()


def _has_easyocr_package() -> bool:
    if _easyocr_import_failed:
        return False
    if _easyocr_module is not None:
        return True
    try:
        return importlib.util.find_spec("easyocr") is not None
    except Exception:
        return False


def _load_easyocr() -> Optional[Any]:
    global _easyocr_module, _easyocr_import_failed
    if _easyocr_import_failed:
        return None
    if _easyocr_module is not None:
        return _easyocr_module
    with _easyocr_lock:
        if _easyocr_import_failed:
            return None
        if _easyocr_module is not None:
            return _easyocr_module
        try:
            import easyocr  # type: ignore

            _easyocr_module = easyocr
            return _easyocr_module
        except Exception:
            _easyocr_import_failed = True
            return None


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
        self._reader_lock = threading.Lock()

    @property
    def ocr_initialized(self) -> bool:
        """Return True once an OCR reader instance has been created."""
        return self._reader is not None

    @property
    def ocr_available(self) -> bool:
        """Return True if EasyOCR is importable and enabled."""
        return self.enable_ocr and (self._reader is not None or _has_easyocr_package()) and not self._ocr_init_failed

    def _get_reader(self) -> Optional[Any]:
        if not self.enable_ocr or self._ocr_init_failed:
            return None
        if self._reader is not None:
            return self._reader
        with self._reader_lock:
            if not self.enable_ocr or self._ocr_init_failed:
                return None
            if self._reader is not None:
                return self._reader
            easyocr_mod = _load_easyocr()
            if easyocr_mod is None:
                self._ocr_init_failed = True
                return None
            try:
                self._reader = easyocr_mod.Reader(["en"], gpu=False, verbose=False)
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
