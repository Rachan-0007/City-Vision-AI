"""Tests for simulator.plate_generator."""

import pytest

from simulator.plate_generator import (
    SUPPORTED_STATES,
    PlateGenerator,
    generate_plate,
    normalize_plate,
    validate_plate,
)


def test_generate_plate_valid_format_all_states():
    for state in SUPPORTED_STATES:
        plate = generate_plate(state=state)
        assert plate.startswith(f"{state} ")
        assert validate_plate(plate) is True


def test_generate_plate_invalid_state_raises():
    with pytest.raises(ValueError):
        generate_plate(state="DL")


def test_plate_generator_uniqueness():
    gen = PlateGenerator(seed=42)
    plates = [gen.generate() for _ in range(500)]
    assert len(plates) == 500
    assert len(set(plates)) == 500
    assert gen.issued_count == 500
    assert all(validate_plate(p) for p in plates)


def test_validate_and_normalize_plate():
    assert normalize_plate("ka-05-mj-4821") == "KA 05 MJ 4821"
    assert normalize_plate("mh12ab1234") == "MH 12 AB 1234"
    assert normalize_plate("  ka_01.ab  1042 ") == "KA 01 AB 1042"
    assert validate_plate("TN 09 GH 6128") is True
    assert validate_plate("kl07uv5562") is True

    # Invalid cases
    assert validate_plate("") is False
    assert validate_plate("DL 01 AB 1234") is False  # Unsupported state
    assert validate_plate("KA 00 AB 1234") is False  # Invalid RTO 00
    assert validate_plate("KA 01 AB 0000") is False  # Invalid number 0000
    assert validate_plate("KA 01 123 1234") is False
