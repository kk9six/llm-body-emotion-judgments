"""H1-H3: context, visualization, and their interaction."""

from __future__ import annotations

import pandas as pd

from analysis.protocol_analysis_shared import (
    FactorialAccuracyResult,
    factorial_hypothesis_test,
    fit_factorial_accuracy,
)
from analysis.protocol_data import LoadedData

HYPOTHESIS_TESTS = (
    (
        "H1",
        "context",
        "positive",
        "Average scenario-context effect across described and visualized movement",
    ),
    (
        "H2",
        "visualized_motion",
        "positive",
        "Average visualized-motion effect across context levels",
    ),
    (
        "H3",
        "context_x_visualized_motion",
        "negative",
        "Context benefit larger for described than visualized movement",
    ),
)


def analyze_h1_h2_h3(data: LoadedData) -> tuple[FactorialAccuracyResult, pd.DataFrame]:
    """Fit the shared factorial model once and test H1, H2, and H3."""
    analysis = fit_factorial_accuracy(data)
    tests = pd.concat(
        [
            factorial_hypothesis_test(
                analysis,
                hypothesis=hypothesis,
                term=term,
                expected_direction=direction,
                interpretation=interpretation,
            )
            for hypothesis, term, direction, interpretation in HYPOTHESIS_TESTS
        ],
        ignore_index=True,
    )
    return analysis, tests
