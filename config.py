"""Central configuration for CityVision AI."""

import os
import tempfile
from pathlib import Path
from typing import Optional

# Base project directory
BASE_DIR = Path(__file__).resolve().parent


def _parse_optional_bool(raw_value: Optional[str]) -> Optional[bool]:
    """Parse an optional boolean environment variable string."""
    if raw_value is None:
        return None
    val = raw_value.strip().lower()
    if not val:
        return None
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


def is_vercel_env() -> bool:
    """Return True when running in a Vercel serverless environment."""
    return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))


def is_render_env() -> bool:
    """Return True when running in a Render deployment environment."""
    if _parse_optional_bool(os.environ.get("RENDER")) is True:
        return True
    return bool(os.environ.get("RENDER_SERVICE_ID") or os.environ.get("RENDER_EXTERNAL_URL"))


def is_ocr_enabled() -> bool:
    """Return whether EasyOCR should be enabled for the current environment.

    Respects explicit ``CITYVISION_ENABLE_OCR`` overrides first; otherwise disables
    EasyOCR on serverless/PaaS hosts (Vercel, Render) where ephemeral storage and
    memory limits make runtime model downloads unsafe, while preserving local OCR.
    """
    explicit = _parse_optional_bool(os.environ.get("CITYVISION_ENABLE_OCR"))
    if explicit is not None:
        return explicit
    return not (is_vercel_env() or is_render_env())


# Serverless / PaaS runtime detection (evaluated at import time and via helpers above)
IS_VERCEL = is_vercel_env()
IS_RENDER = is_render_env()
ENABLE_OCR = is_ocr_enabled()

# Production origins and CORS allowlist
VERCEL_PRODUCTION_ORIGIN = "https://city-vision-ai-two.vercel.app"
RENDER_PRODUCTION_ORIGIN = "https://city-vision-ai.onrender.com"
_extra_origins = [
    item.strip().rstrip("/")
    for item in os.environ.get("CITYVISION_ALLOWED_ORIGINS", "").split(",")
    if item.strip()
]
CORS_ALLOWED_ORIGINS = tuple(
    dict.fromkeys(
        [
            VERCEL_PRODUCTION_ORIGIN,
            RENDER_PRODUCTION_ORIGIN,
            "http://127.0.0.1:5000",
            "http://localhost:5000",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
            *_extra_origins,
        ]
    )
)

# SQLite database path
_env_db_path = os.environ.get("CITYVISION_DB_PATH")
if _env_db_path:
    DB_PATH = Path(_env_db_path)
    DATA_DIR = DB_PATH.parent
elif IS_VERCEL:
    DATA_DIR = Path(tempfile.gettempdir()) / "cityvision"
    DB_PATH = DATA_DIR / "cityvision.db"
else:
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
