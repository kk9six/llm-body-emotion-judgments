"""Schema and standardization for the individual-level analyses."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis import CONDITIONS

CONDITION_NAMES = CONDITIONS

CONDITION_LABELS = {
    "scenario": "Scenario only",
    "described_motion": "Described motion",
    "visualized_motion": "Visualized motion",
    "scenario_described_motion": "Scenario + described motion",
    "scenario_visualized_motion": "Scenario + visualized motion",
}

FACTORIAL_CONDITIONS = {
    "described_motion": (0, 0),
    "visualized_motion": (0, 1),
    "scenario_described_motion": (1, 0),
    "scenario_visualized_motion": (1, 1),
}

EXPECTED_STATE_EMPATHY_SUBSCALES = (
    "affective_empathy",
    "cognitive_empathy",
    "associative_empathy",
)


@dataclass
class LoadedData:
    """Analysis-ready tables and their source audit metadata."""

    participants: pd.DataFrame
    label_trials: pd.DataFrame
    grid_trials: pd.DataFrame
    stimulus: pd.DataFrame
    exclusions: pd.DataFrame
    audit: dict[str, object]


def zscore(values: pd.Series) -> pd.Series:
    """Standardize a numeric series using its sample standard deviation."""
    numeric = pd.to_numeric(values, errors="coerce")
    scale = float(numeric.std(ddof=1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Cannot standardize {values.name!r}: SD is {scale}")
    return (numeric - float(numeric.mean())) / scale
