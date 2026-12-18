"""Tests for database.db_manager."""

import sqlite3

from database.db_manager import DatabaseManager


def test_database_creation_and_seeding(tmp_path):
    db_file = tmp_path / "test_cityvision.db"
    db = DatabaseManager(db_path=db_file)

    assert db_file.exists()

    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "stolen_vehicles" in tables
    assert "alerts" in tables

    stolen = db.get_stolen_vehicles()
    assert len(stolen) >= 10
    assert all(row["data_source"] == "SYNTHETIC_TEST_DATA" for row in stolen)


def test_duplicate_plate_prevention(tmp_path):
    db_file = tmp_path / "test_cityvision.db"
    db = DatabaseManager(db_path=db_file)

    initial_count = len(db.get_stolen_vehicles())

    # Adding a new fictional plate succeeds
    inserted = db.add_stolen_vehicle("KA 19 ZZ 9999", "car", "2024-02-10")
    assert inserted is True
    assert len(db.get_stolen_vehicles()) == initial_count + 1

    # Adding the exact same plate (even unformatted/lowercase) is prevented
    duplicate = db.add_stolen_vehicle("ka19zz9999", "car", "2024-02-10")
    assert duplicate is False
    assert len(db.get_stolen_vehicles()) == initial_count + 1


def test_stolen_vehicle_matching_and_alerts(tmp_path):
    db_file = tmp_path / "test_cityvision.db"
    db = DatabaseManager(db_path=db_file)

    # Normal vehicle (not in stolen list)
    normal_res = db.check_plate("KA 99 XX 1234", camera_id="CAM-01")
    assert normal_res["matched"] is False
    assert normal_res["status"] == "NORMAL"
    assert len(db.get_alerts()) == 0

    # Stolen vehicle (seeded record: KA 01 AB 1042) using unnormalized input
    alert_res = db.check_plate("ka01ab1042", camera_id="CAM-02")
    assert alert_res["matched"] is True
    assert alert_res["status"] == "STOLEN_ALERT"
    assert alert_res["plate_number"] == "KA 01 AB 1042"
    assert alert_res["camera_id"] == "CAM-02"
    assert alert_res["data_source"] == "SYNTHETIC_TEST_DATA"

    # Second alert on another camera
    db.check_plate("MH 12 CD 3391", camera_id="CAM-03")

    all_alerts = db.get_alerts()
    assert len(all_alerts) == 2
    assert all_alerts[0]["plate_number"] == "MH 12 CD 3391"
    assert all_alerts[1]["plate_number"] == "KA 01 AB 1042"

    cam2_alerts = db.get_alerts(camera_id="CAM-02")
    assert len(cam2_alerts) == 1
    assert cam2_alerts[0]["camera_id"] == "CAM-02"


def test_vehicle_sightings_table_and_chronological_history(tmp_path):
    db_file = tmp_path / "test_sightings.db"
    db = DatabaseManager(db_path=db_file)

    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "vehicle_sightings" in tables
    assert "missing_vehicles" in tables

    # Record sightings across CAM-01, CAM-02, CAM-03 with distinct track IDs and OCR methods
    s1 = db.record_sighting(
        plate_number="ka-01-ab-1042",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.93,
        timestamp="2026-12-09T10:00:00+00:00",
    )
    s2 = db.record_sighting(
        plate_number="KA01AB1042",
        camera_id="CAM-02",
        track_id="TRACK-0007",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        ocr_confidence=None,
        timestamp="2026-12-09T10:05:00+00:00",
    )
    s3 = db.record_sighting(
        plate_number="KA 01 AB 1042",
        camera_id="CAM-03",
        track_id="TRACK-0014",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.88,
        timestamp="2026-12-09T10:12:00+00:00",
    )

    assert s1["recorded"] is True
    assert s2["recorded"] is True
    assert s3["recorded"] is True
    assert s1["plate_number"] == "KA 01 AB 1042"
    assert s1["data_source"] == "SYNTHETIC_TEST_DATA"

    # Search using unnormalized formatting
    res = db.search_vehicle("  ka01ab1042 ")
    assert res["found"] is True
    assert res["plate_number"] == "KA 01 AB 1042"
    assert res["vehicle_type"] == "car"
    assert res["total_sightings"] == 3
    assert res["first_sighting"]["camera_id"] == "CAM-01"
    assert res["first_sighting"]["track_id"] == "TRACK-0001"
    assert res["latest_sighting"]["camera_id"] == "CAM-03"
    assert res["latest_sighting"]["track_id"] == "TRACK-0014"
    assert res["latest_camera_id"] == "CAM-03"
    assert "Indiranagar" in res["latest_camera_location"]
    assert "not the vehicle's current location" in res["location_disclaimer"].lower()

    history = db.get_vehicle_history("ka-01 ab1042")
    assert [h["camera_id"] for h in history] == ["CAM-01", "CAM-02", "CAM-03"]
    assert [h["track_id"] for h in history] == ["TRACK-0001", "TRACK-0007", "TRACK-0014"]
    assert history[0]["recognition_method"] == "easyocr"
    assert history[0]["ocr_confidence"] == 0.93
    assert history[1]["recognition_method"] == "synthetic_fallback"
    assert history[1]["ocr_confidence"] is None


def test_sighting_duplicate_prevention_and_cross_camera_preservation(tmp_path):
    db = DatabaseManager(db_path=tmp_path / "test_dedupe.db")

    r1 = db.record_sighting(
        plate_number="MH 12 CD 3391",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T10:00:00+00:00",
        cooldown_seconds=15.0,
    )
    # Same camera within 15s cooldown -> suppressed
    r2 = db.record_sighting(
        plate_number="mh12cd3391",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T10:00:10+00:00",
        cooldown_seconds=15.0,
    )
    # Different camera within 15s -> MUST NOT be discarded
    r3 = db.record_sighting(
        plate_number="MH 12 CD 3391",
        camera_id="CAM-02",
        track_id="TRACK-0009",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.91,
        timestamp="2026-12-09T10:00:10+00:00",
        cooldown_seconds=15.0,
    )
    # Same camera after cooldown expires -> recorded
    r4 = db.record_sighting(
        plate_number="MH 12 CD 3391",
        camera_id="CAM-01",
        track_id="TRACK-0012",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T10:00:20+00:00",
        cooldown_seconds=15.0,
    )

    assert r1["recorded"] is True
    assert r2["recorded"] is False and r2["suppressed"] is True
    assert r3["recorded"] is True
    assert r4["recorded"] is True

    history = db.get_vehicle_history("MH 12 CD 3391")
    assert len(history) == 3
    assert [h["camera_id"] for h in history] == ["CAM-01", "CAM-02", "CAM-01"]


def test_sighting_persistence_across_reconnection_and_unknown_search(tmp_path):
    db_file = tmp_path / "persist.db"
    db1 = DatabaseManager(db_path=db_file)
    db1.record_sighting(
        plate_number="TN 09 GH 6128",
        camera_id="CAM-01",
        track_id="TRACK-0003",
        vehicle_type="bus",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T09:00:00+00:00",
    )
    del db1

    # Reconnect a new DatabaseManager instance to the same SQLite file
    db2 = DatabaseManager(db_path=db_file)
    found = db2.search_vehicle("tn09gh6128")
    assert found["found"] is True
    assert found["total_sightings"] == 1
    assert found["latest_camera_id"] == "CAM-01"
    assert found["vehicle_type"] == "bus"

    # Unknown registration number returns clean empty search result
    unknown = db2.search_vehicle("KA 99 ZZ 0001")
    assert unknown["found"] is False
    assert unknown["plate_number"] == "KA 99 ZZ 0001"
    assert unknown["total_sightings"] == 0
    assert unknown["first_sighting"] is None
    assert unknown["latest_sighting"] is None
    assert unknown["latest_camera_id"] is None
    assert unknown["latest_camera_location"] is None
    assert unknown["sightings"] == []


def test_missing_vehicle_reporting_and_history(tmp_path):
    db_file = tmp_path / "missing.db"
    db = DatabaseManager(db_path=db_file)
    initial_stolen_count = len(db.get_stolen_vehicles())

    db.record_sighting(
        plate_number="KL 07 UV 5562",
        camera_id="CAM-01",
        track_id="TRACK-0002",
        vehicle_type="car",
        recognition_method="synthetic_fallback",
        timestamp="2026-12-09T08:00:00+00:00",
    )
    db.record_sighting(
        plate_number="KL 07 UV 5562",
        camera_id="CAM-03",
        track_id="TRACK-0008",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.95,
        timestamp="2026-12-09T08:15:00+00:00",
    )

    report = db.report_missing_vehicle("kl07uv5562", notes="Synthetic test missing report")
    assert report["plate_number"] == "KL 07 UV 5562"
    assert report["status"] == "MISSING"
    assert report["vehicle_type"] == "car"
    assert report["newly_reported"] is True
    assert report["data_source"] == "SYNTHETIC_TEST_DATA"

    # Does not pollute stolen_vehicles watchlist
    assert len(db.get_stolen_vehicles()) == initial_stolen_count

    search_res = db.search_vehicle("KL 07 UV 5562")
    assert search_res["reported_missing"] is True
    assert search_res["total_sightings"] == 2
    assert search_res["latest_camera_id"] == "CAM-03"
    assert "not the vehicle's current location" in search_res["location_disclaimer"].lower()


def test_permanent_vehicle_identity_and_consistent_type_across_cameras(tmp_path):
    db_file = tmp_path / "perm_identity.db"
    db = DatabaseManager(db_path=db_file)

    # First sighting on CAM-01 establishes permanent vehicle ID and type='car'
    s1 = db.record_sighting(
        plate_number="KA 46 QF 9829",
        camera_id="CAM-01",
        track_id="TRACK-0001",
        vehicle_type="car",
        recognition_method="easyocr",
        ocr_confidence=0.91,
        timestamp="2026-12-09T12:00:00+00:00",
        is_ground_truth=True,
    )
    # Second sighting on CAM-02 has a conflicting heuristic classification ('bike') and different track ID
    s2 = db.record_sighting(
        plate_number="ka-46-qf9829",
        camera_id="CAM-02",
        track_id="TRACK-0018",
        vehicle_type="bike",
        recognition_method="synthetic_fallback",
        ocr_confidence=None,
        timestamp="2026-12-09T12:03:00+00:00",
        is_ground_truth=False,
    )
    # Third sighting on CAM-03 also has a conflicting heuristic classification ('auto_rickshaw')
    s3 = db.record_sighting(
        plate_number="KA46QF9829",
        camera_id="CAM-03",
        track_id="TRACK-0004",
        vehicle_type="auto_rickshaw",
        recognition_method="easyocr",
        ocr_confidence=0.87,
        timestamp="2026-12-09T12:07:00+00:00",
        is_ground_truth=False,
    )

    # Different registration number gets a distinct permanent vehicle ID
    other = db.record_sighting(
        plate_number="MH 11 YN 0035",
        camera_id="CAM-01",
        track_id="TRACK-0002",
        vehicle_type="bike",
        recognition_method="easyocr",
        ocr_confidence=0.95,
        timestamp="2026-12-09T12:01:00+00:00",
        is_ground_truth=True,
    )

    assert s1["permanent_vehicle_id"] is not None
    assert s1["permanent_vehicle_id"] == s2["permanent_vehicle_id"] == s3["permanent_vehicle_id"]
    assert other["permanent_vehicle_id"] != s1["permanent_vehicle_id"]
    assert s1["vehicle_type"] == s2["vehicle_type"] == s3["vehicle_type"] == "car"

    # Reconnect and verify persistence + consistent search result
    db_reconnected = DatabaseManager(db_path=db_file)
    res = db_reconnected.search_vehicle("ka46qf9829")
    assert res["permanent_vehicle_id"] == s1["permanent_vehicle_id"]
    assert res["vehicle_type"] == "car"
    assert res["total_sightings"] == 3
    assert [row["camera_id"] for row in res["sightings"]] == ["CAM-01", "CAM-02", "CAM-03"]
    assert [row["track_id"] for row in res["sightings"]] == ["TRACK-0001", "TRACK-0018", "TRACK-0004"]
    assert all(row["permanent_vehicle_id"] == s1["permanent_vehicle_id"] for row in res["sightings"])
    assert all(row["vehicle_type"] == "car" for row in res["sightings"])


def test_safe_migration_preserves_existing_records_and_backfills_ids(tmp_path):
    legacy_db = tmp_path / "legacy_cityvision.db"
    # Simulate an older schema before `vehicles` table & `permanent_vehicle_id` column existed
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE stolen_vehicles (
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
            CREATE TABLE alerts (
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
            CREATE TABLE vehicle_sightings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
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
            "INSERT INTO alerts (plate_number, camera_id, timestamp) VALUES (?, ?, ?)",
            ("KL 11 ZN 7416", "CAM-01", "2026-12-09T09:00:00+00:00"),
        )
        conn.execute(
            """
            INSERT INTO vehicle_sightings (
                plate_number, camera_id, camera_location, timestamp, track_id,
                vehicle_type, ocr_confidence, recognition_method
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "KL 11 ZN 7416",
                "CAM-01",
                "MG Road Junction (Central Business District)",
                "2026-12-09T09:00:00+00:00",
                "TRACK-0002",
                "car",  # legacy misclassified type; stolen_vehicles says 'truck'
                None,
                "synthetic_fallback",
            ),
        )
        conn.execute(
            """
            INSERT INTO vehicle_sightings (
                plate_number, camera_id, camera_location, timestamp, track_id,
                vehicle_type, ocr_confidence, recognition_method
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "KL 11 ZN 7416",
                "CAM-02",
                "Silk Board Flyover (South Ring Corridor)",
                "2026-12-09T09:05:00+00:00",
                "TRACK-0009",
                "bike",
                0.89,
                "easyocr",
            ),
        )
        conn.commit()

    # Opening DatabaseManager runs safe migration + backfill without deleting records
    db = DatabaseManager(db_path=legacy_db)
    assert len(db.get_alerts()) == 1
    assert len(db.get_stolen_vehicles()) >= 12

    res = db.search_vehicle("KL 11 ZN 7416")
    assert res["permanent_vehicle_id"] is not None
    assert res["total_sightings"] == 2
    assert res["vehicle_type"] == "truck"
    assert all(row["permanent_vehicle_id"] == res["permanent_vehicle_id"] for row in res["sightings"])
    assert all(row["vehicle_type"] == "truck" for row in res["sightings"])
