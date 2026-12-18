"""SQLite database manager for synthetic stolen vehicles and alert logs.

All seeded records and generated alerts are synthetic test data for the
CityVision AI mini project.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import config
from simulator.plate_generator import normalize_plate

# Fictional synthetic test stolen-vehicle records (12 records across KA, MH, TN, KL)
SYNTHETIC_STOLEN_VEHICLES: list[tuple[str, str, str, str]] = [
    ("KA 01 AB 1042", "car", "2022-03-14", "STOLEN"),
    ("KA 05 MJ 4821", "bike", "2023-07-22", "STOLEN"),
    ("KA 03 EF 7730", "auto_rickshaw", "2021-11-05", "STOLEN"),
    ("MH 12 CD 3391", "car", "2020-08-19", "STOLEN"),
    ("MH 02 PQ 8814", "truck", "2019-05-30", "STOLEN"),
    ("MH 14 XY 2507", "bike", "2024-01-12", "STOLEN"),
    ("TN 09 GH 6128", "bus", "2020-12-03", "STOLEN"),
    ("TN 01 KL 9045", "car", "2023-04-17", "STOLEN"),
    ("TN 37 RS 1189", "auto_rickshaw", "2022-09-25", "STOLEN"),
    ("KL 07 UV 5562", "car", "2021-06-11", "STOLEN"),
    ("KL 01 WX 3094", "bike", "2023-10-08", "STOLEN"),
    ("KL 11 ZN 7416", "truck", "2022-02-27", "STOLEN"),
]


class DatabaseManager:
    """Manages SQLite persistence for stolen vehicles and traffic alerts."""

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        seed_defaults: bool = True,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_tables()
        if seed_defaults:
            self.seed_synthetic_stolen_vehicles()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with dictionary-like row access."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialize_tables(self) -> None:
        """Create required database tables if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS stolen_vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL UNIQUE,
                    vehicle_type TEXT NOT NULL,
                    registration_date TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'STOLEN',
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    alert_status TEXT NOT NULL DEFAULT 'ACTIVE',
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    permanent_vehicle_id TEXT NOT NULL UNIQUE,
                    plate_number TEXT NOT NULL UNIQUE,
                    vehicle_type TEXT NOT NULL DEFAULT 'unknown',
                    vehicle_type_source TEXT NOT NULL DEFAULT 'unknown',
                    created_at TEXT NOT NULL,
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vehicles_plate
                ON vehicles (plate_number)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicle_sightings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    permanent_vehicle_id TEXT,
                    plate_number TEXT NOT NULL,
                    camera_id TEXT NOT NULL,
                    camera_location TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    vehicle_type TEXT NOT NULL,
                    ocr_confidence REAL,
                    recognition_method TEXT NOT NULL,
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vehicle_sightings_plate_time
                ON vehicle_sightings (plate_number, timestamp, id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vehicle_sightings_plate_cam_time
                ON vehicle_sightings (plate_number, camera_id, timestamp, id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS missing_vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    permanent_vehicle_id TEXT,
                    plate_number TEXT NOT NULL UNIQUE,
                    vehicle_type TEXT NOT NULL DEFAULT 'unknown',
                    reported_at TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'MISSING',
                    data_source TEXT NOT NULL DEFAULT 'SYNTHETIC_TEST_DATA'
                )
                """
            )
            self._migrate_tables(conn)
            conn.commit()

    def _migrate_tables(self, conn: sqlite3.Connection) -> None:
        """Safely migrate existing tables and backfill permanent vehicle IDs."""
        sighting_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(vehicle_sightings)").fetchall()
        }
        if "permanent_vehicle_id" not in sighting_cols:
            conn.execute("ALTER TABLE vehicle_sightings ADD COLUMN permanent_vehicle_id TEXT")

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_vehicle_sightings_perm_id
            ON vehicle_sightings (permanent_vehicle_id, timestamp, id)
            """
        )

        missing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(missing_vehicles)").fetchall()
        }
        if "permanent_vehicle_id" not in missing_cols:
            conn.execute("ALTER TABLE missing_vehicles ADD COLUMN permanent_vehicle_id TEXT")

        # Backfill permanent vehicle IDs on any legacy vehicle_sightings rows
        unlinked_sightings = conn.execute(
            """
            SELECT id, plate_number, vehicle_type
            FROM vehicle_sightings
            WHERE permanent_vehicle_id IS NULL OR permanent_vehicle_id = ''
            ORDER BY id ASC
            """
        ).fetchall()
        for row in unlinked_sightings:
            norm = normalize_plate(row["plate_number"])
            if not norm:
                continue
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                norm,
                vehicle_type=row["vehicle_type"],
                is_ground_truth=False,
            )
            conn.execute(
                """
                UPDATE vehicle_sightings
                SET permanent_vehicle_id = ?, plate_number = ?, vehicle_type = ?
                WHERE id = ?
                """,
                (
                    vehicle["permanent_vehicle_id"],
                    vehicle["plate_number"],
                    vehicle["vehicle_type"],
                    row["id"],
                ),
            )

        # Backfill permanent vehicle IDs on any legacy missing_vehicles rows
        unlinked_missing = conn.execute(
            """
            SELECT id, plate_number, vehicle_type
            FROM missing_vehicles
            WHERE permanent_vehicle_id IS NULL OR permanent_vehicle_id = ''
            ORDER BY id ASC
            """
        ).fetchall()
        for row in unlinked_missing:
            norm = normalize_plate(row["plate_number"])
            if not norm:
                continue
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                norm,
                vehicle_type=row["vehicle_type"],
                is_ground_truth=False,
            )
            conn.execute(
                """
                UPDATE missing_vehicles
                SET permanent_vehicle_id = ?, plate_number = ?, vehicle_type = ?
                WHERE id = ?
                """,
                (
                    vehicle["permanent_vehicle_id"],
                    vehicle["plate_number"],
                    vehicle["vehicle_type"],
                    row["id"],
                ),
            )

    def _get_or_create_vehicle_conn(
        self,
        conn: sqlite3.Connection,
        normalized_plate: str,
        vehicle_type: Optional[str] = None,
        is_ground_truth: bool = False,
    ) -> dict[str, Any]:
        """Resolve or create the permanent vehicle identity for *normalized_plate*."""
        incoming_type = (vehicle_type or "unknown").strip().lower() or "unknown"

        stolen_row = conn.execute(
            """
            SELECT vehicle_type
            FROM stolen_vehicles
            WHERE plate_number = ?
            LIMIT 1
            """,
            (normalized_plate,),
        ).fetchone()
        stolen_type = (
            stolen_row["vehicle_type"].strip().lower()
            if stolen_row is not None and stolen_row["vehicle_type"]
            else None
        )

        existing = conn.execute(
            """
            SELECT
                id,
                permanent_vehicle_id,
                plate_number,
                vehicle_type,
                vehicle_type_source,
                created_at,
                data_source
            FROM vehicles
            WHERE plate_number = ?
            """,
            (normalized_plate,),
        ).fetchone()

        if existing is not None:
            current_type = (existing["vehicle_type"] or "unknown").strip().lower()
            current_source = (existing["vehicle_type_source"] or "unknown").strip().lower()
            new_type = current_type
            new_source = current_source

            # Authoritative ground truth may upgrade unknown/heuristic records,
            # while uncertain/heuristic detections never overwrite an existing reliable type.
            if is_ground_truth and incoming_type != "unknown":
                if current_source != "ground_truth" or current_type == "unknown":
                    new_type = incoming_type
                    new_source = "ground_truth"
            elif current_type == "unknown":
                if stolen_type and stolen_type != "unknown":
                    new_type = stolen_type
                    new_source = "stolen_registry"
                elif incoming_type != "unknown":
                    new_type = incoming_type
                    new_source = "vision_detection"
            elif current_source == "vision_detection" and stolen_type and stolen_type != "unknown":
                new_type = stolen_type
                new_source = "stolen_registry"

            if new_type != current_type or new_source != current_source:
                conn.execute(
                    """
                    UPDATE vehicles
                    SET vehicle_type = ?, vehicle_type_source = ?
                    WHERE id = ?
                    """,
                    (new_type, new_source, existing["id"]),
                )
                conn.execute(
                    """
                    UPDATE vehicle_sightings
                    SET vehicle_type = ?
                    WHERE permanent_vehicle_id = ?
                    """,
                    (new_type, existing["permanent_vehicle_id"]),
                )
                existing = conn.execute(
                    """
                    SELECT
                        id,
                        permanent_vehicle_id,
                        plate_number,
                        vehicle_type,
                        vehicle_type_source,
                        created_at,
                        data_source
                    FROM vehicles
                    WHERE id = ?
                    """,
                    (existing["id"],),
                ).fetchone()

            return dict(existing)

        if is_ground_truth and incoming_type != "unknown":
            resolved_type = incoming_type
            resolved_source = "ground_truth"
        elif stolen_type and stolen_type != "unknown":
            resolved_type = stolen_type
            resolved_source = "stolen_registry"
        elif incoming_type != "unknown":
            resolved_type = incoming_type
            resolved_source = "vision_detection"
        else:
            resolved_type = "unknown"
            resolved_source = "unknown"

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        temp_id = f"__PENDING_{normalized_plate}"
        cursor = conn.execute(
            """
            INSERT INTO vehicles (
                permanent_vehicle_id,
                plate_number,
                vehicle_type,
                vehicle_type_source,
                created_at,
                data_source
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                temp_id,
                normalized_plate,
                resolved_type,
                resolved_source,
                created_at,
                "SYNTHETIC_TEST_DATA",
            ),
        )
        row_id = cursor.lastrowid
        perm_id = f"PVEH-{row_id:04d}"
        conn.execute(
            """
            UPDATE vehicles
            SET permanent_vehicle_id = ?
            WHERE id = ?
            """,
            (perm_id, row_id),
        )
        row = conn.execute(
            """
            SELECT
                id,
                permanent_vehicle_id,
                plate_number,
                vehicle_type,
                vehicle_type_source,
                created_at,
                data_source
            FROM vehicles
            WHERE id = ?
            """,
            (row_id,),
        ).fetchone()
        return dict(row)

    def get_vehicle(self, plate_number: str) -> Optional[dict[str, Any]]:
        """Return the permanent vehicle identity record for *plate_number*, or None."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    id,
                    permanent_vehicle_id,
                    plate_number,
                    vehicle_type,
                    vehicle_type_source,
                    created_at,
                    data_source
                FROM vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()
        return dict(row) if row is not None else None

    def seed_synthetic_stolen_vehicles(self) -> int:
        """Insert default fictional stolen-vehicle records without duplicates."""
        inserted = 0
        for plate, vehicle_type, reg_date, status in SYNTHETIC_STOLEN_VEHICLES:
            if self.add_stolen_vehicle(plate, vehicle_type, reg_date, status):
                inserted += 1
        return inserted

    def add_stolen_vehicle(
        self,
        plate_number: str,
        vehicle_type: str,
        registration_date: str,
        status: str = "STOLEN",
    ) -> bool:
        """Insert a synthetic stolen vehicle record.

        Returns True if inserted, or False if the plate already exists.
        """
        normalized = normalize_plate(plate_number)
        vtype = vehicle_type.strip().lower()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO stolen_vehicles (
                    plate_number, vehicle_type, registration_date, status, data_source
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    normalized,
                    vtype,
                    registration_date.strip(),
                    status.strip().upper(),
                    "SYNTHETIC_TEST_DATA",
                ),
            )
            inserted = cursor.rowcount > 0
            if inserted and vtype and vtype != "unknown":
                existing_veh = conn.execute(
                    """
                    SELECT id, permanent_vehicle_id, vehicle_type_source
                    FROM vehicles
                    WHERE plate_number = ?
                    """,
                    (normalized,),
                ).fetchone()
                if existing_veh is not None and existing_veh["vehicle_type_source"] in (
                    "unknown",
                    "vision_detection",
                ):
                    conn.execute(
                        """
                        UPDATE vehicles
                        SET vehicle_type = ?, vehicle_type_source = 'stolen_registry'
                        WHERE id = ?
                        """,
                        (vtype, existing_veh["id"]),
                    )
                    conn.execute(
                        """
                        UPDATE vehicle_sightings
                        SET vehicle_type = ?
                        WHERE permanent_vehicle_id = ?
                        """,
                        (vtype, existing_veh["permanent_vehicle_id"]),
                    )
            conn.commit()
            return inserted

    def get_stolen_vehicles(self) -> list[dict[str, Any]]:
        """Return all synthetic stolen vehicle records."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, plate_number, vehicle_type, registration_date, status, data_source
                FROM stolen_vehicles
                ORDER BY id ASC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def check_plate(self, plate_number: str, camera_id: str) -> dict[str, Any]:
        """Check whether *plate_number* matches a stolen vehicle record.

        If matched, creates an alert record in the alerts table and returns
        a STOLEN_ALERT dictionary. Otherwise returns a NORMAL status dictionary.
        """
        normalized = normalize_plate(plate_number)
        with self._connect() as conn:
            match = conn.execute(
                """
                SELECT id, plate_number, vehicle_type, registration_date, status, data_source
                FROM stolen_vehicles
                WHERE plate_number = ? AND status = 'STOLEN'
                """,
                (normalized,),
            ).fetchone()

            if match is None:
                return {
                    "matched": False,
                    "status": "NORMAL",
                    "plate_number": normalized,
                    "camera_id": camera_id,
                }

            timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            cursor = conn.execute(
                """
                INSERT INTO alerts (
                    plate_number, camera_id, timestamp, alert_status, data_source
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (normalized, camera_id, timestamp, "ACTIVE", "SYNTHETIC_TEST_DATA"),
            )
            conn.commit()

            return {
                "matched": True,
                "status": "STOLEN_ALERT",
                "alert_id": cursor.lastrowid,
                "plate_number": match["plate_number"],
                "vehicle_type": match["vehicle_type"],
                "registration_date": match["registration_date"],
                "camera_id": camera_id,
                "timestamp": timestamp,
                "alert_status": "ACTIVE",
                "data_source": match["data_source"],
            }

    def get_alerts(
        self,
        limit: int = 50,
        camera_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve alert history ordered from newest to oldest."""
        with self._connect() as conn:
            if camera_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, plate_number, camera_id, timestamp, alert_status, data_source
                    FROM alerts
                    WHERE camera_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (camera_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, plate_number, camera_id, timestamp, alert_status, data_source
                    FROM alerts
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _parse_iso_timestamp(ts: str) -> Optional[datetime]:
        """Parse an ISO-8601 timestamp string into an aware UTC datetime."""
        try:
            dt = datetime.fromisoformat(ts)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def record_sighting(
        self,
        plate_number: str,
        camera_id: str,
        track_id: str,
        vehicle_type: str = "unknown",
        recognition_method: str = "synthetic_fallback",
        ocr_confidence: Optional[float] = None,
        camera_location: Optional[str] = None,
        timestamp: Optional[str] = None,
        cooldown_seconds: float = 0.0,
        data_source: str = "SYNTHETIC_TEST_DATA",
        is_ground_truth: bool = False,
    ) -> dict[str, Any]:
        """Record a vehicle sighting in SQLite linked to a permanent vehicle ID."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            raise ValueError("plate_number must not be empty")

        cam_id = camera_id.strip()
        if not cam_id:
            raise ValueError("camera_id must not be empty")

        trk_id = track_id.strip()
        if not trk_id:
            raise ValueError("track_id must not be empty")

        loc = (
            camera_location.strip()
            if camera_location and camera_location.strip()
            else config.get_camera_location(cam_id)
        )
        ts = (
            timestamp.strip()
            if timestamp and timestamp.strip()
            else datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        vtype = (vehicle_type or "unknown").strip().lower()
        method = (recognition_method or "synthetic_fallback").strip().lower()
        conf = round(float(ocr_confidence), 4) if ocr_confidence is not None else None
        source = (data_source or "SYNTHETIC_TEST_DATA").strip()
        cooldown = max(0.0, float(cooldown_seconds))

        with self._connect() as conn:
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                normalized,
                vehicle_type=vtype,
                is_ground_truth=is_ground_truth,
            )
            perm_id = vehicle["permanent_vehicle_id"]
            canonical_vtype = vehicle["vehicle_type"]

            if cooldown > 0.0:
                prev = conn.execute(
                    """
                    SELECT id, timestamp
                    FROM vehicle_sightings
                    WHERE plate_number = ? AND camera_id = ?
                    ORDER BY timestamp DESC, id DESC
                    LIMIT 1
                    """,
                    (normalized, cam_id),
                ).fetchone()
                if prev is not None:
                    prev_dt = self._parse_iso_timestamp(prev["timestamp"])
                    curr_dt = self._parse_iso_timestamp(ts)
                    if prev_dt is not None and curr_dt is not None:
                        elapsed = (curr_dt - prev_dt).total_seconds()
                        if 0.0 <= elapsed < cooldown:
                            conn.commit()
                            return {
                                "recorded": False,
                                "suppressed": True,
                                "sighting_id": prev["id"],
                                "permanent_vehicle_id": perm_id,
                                "plate_number": normalized,
                                "vehicle_type": canonical_vtype,
                                "camera_id": cam_id,
                                "camera_location": loc,
                                "timestamp": ts,
                            }

            cursor = conn.execute(
                """
                INSERT INTO vehicle_sightings (
                    permanent_vehicle_id,
                    plate_number,
                    camera_id,
                    camera_location,
                    timestamp,
                    track_id,
                    vehicle_type,
                    ocr_confidence,
                    recognition_method,
                    data_source
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    perm_id,
                    normalized,
                    cam_id,
                    loc,
                    ts,
                    trk_id,
                    canonical_vtype,
                    conf,
                    method,
                    source,
                ),
            )
            conn.commit()
            sighting_id = cursor.lastrowid

        return {
            "recorded": True,
            "suppressed": False,
            "sighting_id": sighting_id,
            "id": sighting_id,
            "permanent_vehicle_id": perm_id,
            "plate_number": normalized,
            "camera_id": cam_id,
            "camera_location": loc,
            "timestamp": ts,
            "track_id": trk_id,
            "vehicle_type": canonical_vtype,
            "ocr_confidence": conf,
            "recognition_method": method,
            "data_source": source,
        }

    def get_vehicle_history(self, plate_number: str) -> list[dict[str, Any]]:
        """Return complete chronological sightings for *plate_number* (oldest first)."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.id,
                    COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                    s.plate_number,
                    s.camera_id,
                    s.camera_location,
                    s.timestamp,
                    s.track_id,
                    COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                    s.ocr_confidence,
                    s.recognition_method,
                    s.data_source
                FROM vehicle_sightings s
                LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                WHERE s.plate_number = ?
                ORDER BY s.timestamp ASC, s.id ASC
                """,
                (normalized,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_latest_sighting(self, plate_number: str) -> Optional[dict[str, Any]]:
        """Return the latest recorded sighting for *plate_number*, or None."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    s.id,
                    COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                    s.plate_number,
                    s.camera_id,
                    s.camera_location,
                    s.timestamp,
                    s.track_id,
                    COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                    s.ocr_confidence,
                    s.recognition_method,
                    s.data_source
                FROM vehicle_sightings s
                LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                WHERE s.plate_number = ?
                ORDER BY s.timestamp DESC, s.id DESC
                LIMIT 1
                """,
                (normalized,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_recent_sightings(
        self,
        limit: int = 50,
        camera_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Retrieve recent vehicle sightings ordered from newest to oldest."""
        with self._connect() as conn:
            if camera_id is not None:
                rows = conn.execute(
                    """
                    SELECT
                        s.id,
                        COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                        s.plate_number,
                        s.camera_id,
                        s.camera_location,
                        s.timestamp,
                        s.track_id,
                        COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                        s.ocr_confidence,
                        s.recognition_method,
                        s.data_source
                    FROM vehicle_sightings s
                    LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                    WHERE s.camera_id = ?
                    ORDER BY s.timestamp DESC, s.id DESC
                    LIMIT ?
                    """,
                    (camera_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        s.id,
                        COALESCE(s.permanent_vehicle_id, v.permanent_vehicle_id) AS permanent_vehicle_id,
                        s.plate_number,
                        s.camera_id,
                        s.camera_location,
                        s.timestamp,
                        s.track_id,
                        COALESCE(v.vehicle_type, s.vehicle_type) AS vehicle_type,
                        s.ocr_confidence,
                        s.recognition_method,
                        s.data_source
                    FROM vehicle_sightings s
                    LEFT JOIN vehicles v ON v.plate_number = s.plate_number
                    ORDER BY s.timestamp DESC, s.id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def report_missing_vehicle(
        self,
        plate_number: str,
        vehicle_type: Optional[str] = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Mark a synthetic test vehicle as reported missing in SQLite."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            raise ValueError("plate_number must not be empty")

        reported_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        clean_notes = (notes or "").strip()
        incoming_type = (vehicle_type or "").strip().lower() or None

        with self._connect() as conn:
            vehicle = self._get_or_create_vehicle_conn(
                conn,
                normalized,
                vehicle_type=incoming_type,
                is_ground_truth=False,
            )
            perm_id = vehicle["permanent_vehicle_id"]
            resolved_type = vehicle["vehicle_type"]

            existing = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()

            if existing is None:
                conn.execute(
                    """
                    INSERT INTO missing_vehicles (
                        permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        perm_id,
                        normalized,
                        resolved_type,
                        reported_at,
                        clean_notes,
                        "MISSING",
                        "SYNTHETIC_TEST_DATA",
                    ),
                )
                newly_reported = True
            else:
                updated_notes = clean_notes if clean_notes else existing["notes"]
                conn.execute(
                    """
                    UPDATE missing_vehicles
                    SET permanent_vehicle_id = ?,
                        vehicle_type = ?,
                        notes = ?,
                        status = 'MISSING'
                    WHERE plate_number = ?
                    """,
                    (perm_id, resolved_type, updated_notes, normalized),
                )
                newly_reported = existing["status"] != "MISSING"
            conn.commit()

            row = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()

        report = dict(row) if row is not None else {}
        report["newly_reported"] = newly_reported
        return report

    def get_missing_vehicle(self, plate_number: str) -> Optional[dict[str, Any]]:
        """Return missing-vehicle report record for *plate_number*, or None."""
        normalized = normalize_plate(plate_number)
        if not normalized:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                WHERE plate_number = ?
                """,
                (normalized,),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_missing_vehicles(self) -> list[dict[str, Any]]:
        """Return all reported missing synthetic vehicles ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, permanent_vehicle_id, plate_number, vehicle_type, reported_at, notes, status, data_source
                FROM missing_vehicles
                ORDER BY id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def search_vehicle(self, plate_number: str) -> dict[str, Any]:
        """Search permanent vehicle identity, sightings, and missing status for *plate_number*."""
        normalized = normalize_plate(plate_number)
        vehicle_record = self.get_vehicle(normalized)
        sightings = self.get_vehicle_history(normalized)
        missing_report = self.get_missing_vehicle(normalized)

        is_stolen = False
        if normalized:
            with self._connect() as conn:
                stolen_row = conn.execute(
                    """
                    SELECT 1 FROM stolen_vehicles
                    WHERE plate_number = ? AND status = 'STOLEN'
                    LIMIT 1
                    """,
                    (normalized,),
                ).fetchone()
                is_stolen = stolen_row is not None

        first_sighting = sightings[0] if sightings else None
        latest_sighting = sightings[-1] if sightings else None

        permanent_vehicle_id = (
            vehicle_record["permanent_vehicle_id"]
            if vehicle_record is not None
            else (latest_sighting.get("permanent_vehicle_id") if latest_sighting else None)
        )

        vehicle_type: Optional[str] = None
        if vehicle_record is not None:
            vehicle_type = vehicle_record["vehicle_type"]
        elif latest_sighting is not None:
            vehicle_type = latest_sighting["vehicle_type"]
        elif missing_report is not None:
            vehicle_type = missing_report["vehicle_type"]

        return {
            "query": plate_number,
            "permanent_vehicle_id": permanent_vehicle_id,
            "plate_number": normalized,
            "found": len(sightings) > 0,
            "vehicle_type": vehicle_type,
            "vehicle_type_source": vehicle_record["vehicle_type_source"] if vehicle_record else None,
            "total_sightings": len(sightings),
            "first_sighting": first_sighting,
            "latest_sighting": latest_sighting,
            "latest_camera_id": latest_sighting["camera_id"] if latest_sighting else None,
            "latest_camera_location": latest_sighting["camera_location"] if latest_sighting else None,
            "location_disclaimer": (
                "Historical record only: latest recorded camera sighting, not the vehicle's current location."
                if latest_sighting
                else None
            ),
            "reported_missing": (
                missing_report is not None and missing_report.get("status") == "MISSING"
            ),
            "missing_report": missing_report,
            "is_stolen_watchlist": is_stolen,
            "sightings": sightings,
            "data_source": "SYNTHETIC_TEST_DATA",
        }
