"""Run H4 with full factor indicators and sum-to-zero coefficient constraints."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import linalg

from analysis import TIPI_TRAITS
from analysis.protocol_data import CONDITION_NAMES


def _sum_zero_basis(level_count: int) -> np.ndarray:
    """Orthonormal basis for coefficients whose sum is zero."""
    return linalg.helmert(level_count, full=False).T


def _coefficient_structure(
    emotion_levels: Sequence[str],
) -> tuple[list[str], np.ndarray, list[str]]:
    emotions = list(emotion_levels)
    full_names = [
        "intercept",
        *(f"intended[{level}]" for level in emotions),
        *(f"condition[{level}]" for level in CONDITION_NAMES),
        *(f"z_{trait}" for trait in TIPI_TRAITS),
        *(
            f"condition[{condition_name}]:z_{trait}"
            for trait in TIPI_TRAITS
            for condition_name in CONDITION_NAMES
        ),
    ]
    emotion_basis = _sum_zero_basis(len(emotions))
    condition_basis = _sum_zero_basis(len(CONDITION_NAMES))
    transform = linalg.block_diag(
        np.ones((1, 1)),
        emotion_basis,
        condition_basis,
        np.eye(len(TIPI_TRAITS)),
        *(condition_basis for _ in TIPI_TRAITS),
    )
    reduced_names = [
        "intercept",
        *(f"intended_contrast[{index}]" for index in range(1, len(emotions))),
        *(f"condition_contrast[{index}]" for index in range(1, len(CONDITION_NAMES))),
        *(f"z_{trait}" for trait in TIPI_TRAITS),
        *(
            f"condition_contrast[{index}]:z_{trait}"
            for trait in TIPI_TRAITS
            for index in range(1, len(CONDITION_NAMES))
        ),
    ]
    return full_names, transform, reduced_names


def _full_design(
    frame: pd.DataFrame, emotion_levels: Sequence[str]
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    emotions = list(emotion_levels)
    intended = np.column_stack(
        [(frame["intended_emotion"].to_numpy() == level) for level in emotions]
    ).astype(float)
    condition = np.column_stack(
        [(frame["condition"].to_numpy() == level) for level in CONDITION_NAMES]
    ).astype(float)
    traits = frame[[f"z_{name}" for name in TIPI_TRAITS]].to_numpy(dtype=float)

    full = np.column_stack(
        [
            np.ones(len(frame)),
            intended,
            condition,
            traits,
            *(condition * traits[:, index, None] for index in range(len(TIPI_TRAITS))),
        ]
    )
    full_names, transform, reduced_names = _coefficient_structure(emotions)
    return full, full_names, transform, reduced_names


def _make_h4_sum_to_zero_design(
    frame: pd.DataFrame, emotion_levels: Sequence[str]
) -> tuple[np.ndarray, list[str], dict[str, list[int]]]:
    full, _, transform, names = _full_design(frame, emotion_levels)
    interaction_start = 1 + len(emotion_levels) - 1 + len(CONDITION_NAMES) - 1 + len(TIPI_TRAITS)
    interaction_width = len(CONDITION_NAMES) - 1
    interaction_indices = {
        trait: list(
            range(
                interaction_start + trait_index * interaction_width,
                interaction_start + (trait_index + 1) * interaction_width,
            )
        )
        for trait_index, trait in enumerate(TIPI_TRAITS)
    }
    return full @ transform, names, interaction_indices
