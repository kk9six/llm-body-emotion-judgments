"""H6: test alexithymia moderation of condition effects on accuracy."""

from __future__ import annotations

from analysis.protocol_analysis_shared import (
    AccuracyModerationResult,
    fit_accuracy_moderation,
)
from analysis.protocol_data import LoadedData


def analyze_h6(data: LoadedData) -> AccuracyModerationResult:
    """Fit the condition-by-alexithymia accuracy moderation model."""
    return fit_accuracy_moderation(
        data,
        hypothesis="H6",
        score="z_alexithymia_total",
        moderator_label="Alexithymia",
    )
