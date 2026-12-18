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
