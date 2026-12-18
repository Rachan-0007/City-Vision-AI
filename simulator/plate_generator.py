"""Synthetic Indian-style number plate generator and validator.

All generated plates are fictional and intended solely for synthetic
traffic simulation and testing.
"""

from __future__ import annotations

import random
import re
from typing import Iterable, Optional

SUPPORTED_STATES = ("KA", "MH", "TN", "KL")

# Letters excluding I and O to avoid visual ambiguity with 1 and 0 during OCR.
PLATE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

# Canonical format: "KA 01 AB 1234" (1 or 2 series letters supported in validation).
PLATE_PATTERN = re.compile(r"^(KA|MH|TN|KL)\s+(\d{2})\s+([A-Z]{1,2})\s+(\d{4})$")
COMPACT_PLATE_PATTERN = re.compile(r"^(KA|MH|TN|KL)[\s\-]?(\d{2})[\s\-]?([A-Z]{1,2})[\s\-]?(\d{4})$")
GENERIC_PLATE_PATTERN = re.compile(r"^([A-Z]{2})(\d{2})([A-Z]{1,2})(\d{4})$")


def normalize_plate(plate: str) -> str:
    """Normalize a plate string into canonical 'SS DD LL NNNN' format."""
    if not isinstance(plate, str):
        return ""
    stripped = plate.strip().upper()
    if not stripped:
        return ""
    cleaned = re.sub(r"[\s\-_.]+", "", stripped)
    match = COMPACT_PLATE_PATTERN.match(cleaned) or GENERIC_PLATE_PATTERN.match(cleaned)
    if not match:
        return " ".join(stripped.split())
    state, rto, series, number = match.groups()
    return f"{state} {rto} {series} {number}"


def validate_plate(plate: str) -> bool:
    """Return True if *plate* matches a supported Indian registration format."""
    if not isinstance(plate, str) or not plate.strip():
        return False
    normalized = normalize_plate(plate)
    match = PLATE_PATTERN.match(normalized)
    if not match:
        return False
    _, rto, _, number = match.groups()
    # RTO codes 01-99 and registration numbers 0001-9999 are valid.
    return rto != "00" and number != "0000"


class PlateGenerator:
    """Generates unique fictional Indian-style registration plates."""

    def __init__(
        self,
        existing_plates: Optional[Iterable[str]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._issued: set[str] = set()
        if existing_plates:
            for plate in existing_plates:
                self._issued.add(normalize_plate(plate))

    @property
    def issued_count(self) -> int:
        """Return the number of unique plates tracked by this generator."""
        return len(self._issued)

    def generate(self, state: Optional[str] = None, max_attempts: int = 1000) -> str:
        """Generate a unique fictional Indian plate for KA, MH, TN, or KL."""
        if state is not None:
            state = state.strip().upper()
            if state not in SUPPORTED_STATES:
                raise ValueError(
                    f"Unsupported state '{state}'. Expected one of {SUPPORTED_STATES}."
                )

        for _ in range(max_attempts):
            chosen_state = state or self._rng.choice(SUPPORTED_STATES)
            rto_code = f"{self._rng.randint(1, 75):02d}"
            series = "".join(self._rng.choices(PLATE_LETTERS, k=2))
            number = f"{self._rng.randint(1, 9999):04d}"
            plate = f"{chosen_state} {rto_code} {series} {number}"

            if plate not in self._issued:
                self._issued.add(plate)
                return plate

        raise RuntimeError("Unable to generate a unique plate within max_attempts.")


# Default module-level generator for convenient single calls.
_default_generator = PlateGenerator()


def generate_plate(state: Optional[str] = None) -> str:
    """Generate a unique fictional Indian-style number plate."""
    return _default_generator.generate(state=state)
