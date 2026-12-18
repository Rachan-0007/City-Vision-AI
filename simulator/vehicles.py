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
