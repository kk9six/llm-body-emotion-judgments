"""H5: test state-empathy moderation of condition effects on accuracy."""

from __future__ import annotations

from analysis.protocol_analysis_shared import (
    AccuracyModerationResult,
    fit_accuracy_moderation,
)
from analysis.protocol_data import LoadedData


def analyze_h5(data: LoadedData) -> AccuracyModerationResult:
    """Fit the condition-by-state-empathy accuracy moderation model."""
    return fit_accuracy_moderation(
        data,
        hypothesis="H5",
        score="z_state_empathy_total",
        moderator_label="State empathy",
    )
