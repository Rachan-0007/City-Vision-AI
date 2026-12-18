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
