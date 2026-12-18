"""Congestion level classification based on configurable density thresholds."""

from __future__ import annotations

from typing import Any

import config


class CongestionClassifier:
    """Classifies traffic density scores into LOW, MODERATE, or HEAVY."""

    def __init__(
        self,
        low_max: float | None = None,
        moderate_max: float | None = None,
    ) -> None:
        self.low_max = (
            float(low_max)
            if low_max is not None
            else float(config.CONGESTION_SCORE_THRESHOLDS["LOW_MAX"])
        )
        self.moderate_max = (
            float(moderate_max)
            if moderate_max is not None
            else float(config.CONGESTION_SCORE_THRESHOLDS["MODERATE_MAX"])
        )
        if self.low_max >= self.moderate_max:
            raise ValueError("low_max must be strictly less than moderate_max.")

    def classify(self, density_score: float) -> dict[str, Any]:
        """Classify *density_score* into LOW, MODERATE, or HEAVY."""
        score = round(max(0.0, min(100.0, float(density_score))), 2)
        if score < self.low_max:
            category = "LOW"
        elif score <= self.moderate_max:
            category = "MODERATE"
        else:
            category = "HEAVY"

        return {
            "congestion_category": category,
            "density_score": score,
        }
