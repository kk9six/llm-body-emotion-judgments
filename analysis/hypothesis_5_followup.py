"""Exploratory state-empathy subscale and emotion follow-ups for H5."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import special, stats

from analysis.protocol_analysis_shared import (
    AccuracyModerationResult,
    GLMMResult,
    _bh_adjust,
    fit_accuracy_moderation,
    fit_crossed_glmm,
    model_diagnostic_row,
)
from analysis.protocol_data import (
    CONDITION_NAMES,
    EXPECTED_STATE_EMPATHY_SUBSCALES,
    LoadedData,
)

H5_SUBSCALES = (
    ("affective_empathy", "Affective empathy"),
    ("cognitive_empathy", "Cognitive empathy"),
    ("associative_empathy", "Associative empathy"),
)
CRITICAL_95 = float(stats.norm.ppf(0.975))
HERMITE_NODES, HERMITE_WEIGHTS = np.polynomial.hermite.hermgauss(40)


@dataclass
class H5ExtendedResult:
    """Original H5 plus exploratory subscale and emotion-cell analyses."""

    total: AccuracyModerationResult
    subscales: dict[str, AccuracyModerationResult]
    emotion_models: dict[str, GLMMResult]
    tables: dict[str, pd.DataFrame]


def _linear_contrast(model: GLMMResult, contrast: np.ndarray) -> dict[str, float]:
    estimate = float(contrast @ model.beta)
    variance = float(contrast @ model.covariance @ contrast)
    standard_error = float(np.sqrt(max(variance, 0.0)))
    z_value = estimate / standard_error if standard_error > 0 else float("nan")
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci95_low": estimate - CRITICAL_95 * standard_error,
        "ci95_high": estimate + CRITICAL_95 * standard_error,
        "z": z_value,
        "p_value": float(2 * stats.norm.sf(abs(z_value))),
    }


def _linear_wald(model: GLMMResult, contrasts: Sequence[np.ndarray]) -> tuple[float, int, float]:
    matrix = np.row_stack(contrasts)
    estimates = matrix @ model.beta
    covariance = matrix @ model.covariance @ matrix.T
    degrees_freedom = int(np.linalg.matrix_rank(covariance, tol=1e-10))
    statistic = float(estimates @ np.linalg.pinv(covariance, rcond=1e-10) @ estimates)
    return statistic, degrees_freedom, float(stats.chi2.sf(statistic, degrees_freedom))


def _equality_contrasts(vectors: Sequence[np.ndarray]) -> list[np.ndarray]:
    return [vector - vectors[0] for vector in vectors[1:]]


def _make_emotion_condition_design(
    frame: pd.DataFrame,
    score: str,
    emotion_levels: Sequence[str],
) -> tuple[
    np.ndarray,
    list[str],
    dict[tuple[str, str], np.ndarray],
    dict[tuple[str, str], np.ndarray],
]:
    """Create saturated cell means and one empathy slope per cell.

    Reference coding is used so the shared GLMM receives a genuine intercept
    and therefore starts all cells near the observed overall log odds.
    """
    cells = [(condition, emotion) for condition in CONDITION_NAMES for emotion in emotion_levels]
    cell_lookup = {cell: index for index, cell in enumerate(cells)}
    cell_codes = np.asarray(
        [
            cell_lookup[(condition, emotion)]
            for condition, emotion in zip(frame["condition"], frame["intended_emotion"])
        ],
        dtype=int,
    )
    cell_matrix = np.zeros((len(frame), len(cells)))
    cell_matrix[np.arange(len(frame)), cell_codes] = 1.0
    cell_dummies = cell_matrix[:, 1:]
    moderator = frame[score].to_numpy(dtype=float)
    design = np.column_stack(
        [
            np.ones((len(frame), 1)),
            cell_dummies,
            moderator[:, None],
            cell_dummies * moderator[:, None],
        ]
    )
    reference_condition, reference_emotion = cells[0]
    names = [
        "intercept",
        *[f"cell[{condition}|{emotion}]" for condition, emotion in cells[1:]],
        score,
        *[f"cell[{condition}|{emotion}]:{score}" for condition, emotion in cells[1:]],
    ]
    if design.shape[1] != len(names):
        raise ValueError("H5 emotion-condition design dimensions do not match")

    n_parameters = len(names)
    slope_start = len(cells)
    mean_vectors: dict[tuple[str, str], np.ndarray] = {}
    slope_vectors: dict[tuple[str, str], np.ndarray] = {}
    for cell_index, cell in enumerate(cells):
        mean = np.zeros(n_parameters)
        mean[0] = 1.0
        slope = np.zeros(n_parameters)
        slope[slope_start] = 1.0
        if cell_index > 0:
            mean[cell_index] = 1.0
            slope[slope_start + cell_index] = 1.0
        mean_vectors[cell] = mean
        slope_vectors[cell] = slope

    if names[0] != "intercept" or cells[0] != (
        reference_condition,
        reference_emotion,
    ):
        raise AssertionError("Unexpected H5 reference cell")
    return design, names, mean_vectors, slope_vectors


def _marginal_probability_and_derivative(
    linear_predictor: float, random_variance: float
) -> tuple[float, float]:
    shifted = linear_predictor + np.sqrt(2 * random_variance) * HERMITE_NODES
    probabilities = special.expit(shifted)
    probability = float(np.dot(HERMITE_WEIGHTS, probabilities) / np.sqrt(np.pi))
    derivative = float(
        np.dot(HERMITE_WEIGHTS, probabilities * (1 - probabilities)) / np.sqrt(np.pi)
    )
    return probability, derivative


def _probability_prediction(
    model: GLMMResult,
    contrast: np.ndarray,
) -> dict[str, float]:
    eta = float(contrast @ model.beta)
    eta_variance = float(contrast @ model.covariance @ contrast)
    eta_standard_error = float(np.sqrt(max(eta_variance, 0.0)))
    random_variance = model.participant_variance + model.item_variance
    probability, _ = _marginal_probability_and_derivative(eta, random_variance)
    lower, _ = _marginal_probability_and_derivative(
        eta - CRITICAL_95 * eta_standard_error, random_variance
    )
    upper, _ = _marginal_probability_and_derivative(
        eta + CRITICAL_95 * eta_standard_error, random_variance
    )
    return {
        "probability": probability,
        "ci95_low": lower,
        "ci95_high": upper,
        "eta": eta,
        "eta_standard_error": eta_standard_error,
    }


def _probability_change(
    model: GLMMResult,
    mean_vector: np.ndarray,
    slope_vector: np.ndarray,
    first_score: float = 0.0,
    second_score: float = 1.0,
) -> dict[str, object]:
    first_vector = mean_vector + first_score * slope_vector
    second_vector = mean_vector + second_score * slope_vector
    first_eta = float(first_vector @ model.beta)
    second_eta = float(second_vector @ model.beta)
    random_variance = model.participant_variance + model.item_variance
    first_probability, first_derivative = _marginal_probability_and_derivative(
        first_eta, random_variance
    )
    second_probability, second_derivative = _marginal_probability_and_derivative(
        second_eta, random_variance
    )
    gradient = second_derivative * second_vector - first_derivative * first_vector
    standard_error = float(np.sqrt(max(float(gradient @ model.covariance @ gradient), 0.0)))
    estimate = second_probability - first_probability
    z_value = estimate / standard_error if standard_error > 0 else float("nan")
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci95_low": max(-1.0, estimate - CRITICAL_95 * standard_error),
        "ci95_high": min(1.0, estimate + CRITICAL_95 * standard_error),
        "z": z_value,
        "p_value": float(2 * stats.norm.sf(abs(z_value))),
        "gradient": gradient,
    }


def _difference_between_probability_changes(
    model: GLMMResult,
    first_mean: np.ndarray,
    first_slope: np.ndarray,
    second_mean: np.ndarray,
    second_slope: np.ndarray,
) -> dict[str, float]:
    first = _probability_change(model, first_mean, first_slope)
    second = _probability_change(model, second_mean, second_slope)
    estimate = float(first["estimate"] - second["estimate"])
    gradient = np.asarray(first["gradient"]) - np.asarray(second["gradient"])
    standard_error = float(np.sqrt(max(float(gradient @ model.covariance @ gradient), 0.0)))
    z_value = estimate / standard_error if standard_error > 0 else float("nan")
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci95_low": max(-1.0, estimate - CRITICAL_95 * standard_error),
        "ci95_high": min(1.0, estimate + CRITICAL_95 * standard_error),
        "z": z_value,
        "p_value": float(2 * stats.norm.sf(abs(z_value))),
    }


def _add_grouped_bh(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
    source_column: str,
    target_column: str,
) -> None:
    frame[target_column] = frame.groupby(list(group_columns))[source_column].transform(_bh_adjust)


def _empathy_descriptive_tables(data: LoadedData) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = [*EXPECTED_STATE_EMPATHY_SUBSCALES, "state_empathy_total"]
    rows: list[dict[str, object]] = []
    groups = [("all", data.participants)] + [
        (condition, data.participants.loc[data.participants["condition"] == condition])
        for condition in CONDITION_NAMES
    ]
    labels = dict(H5_SUBSCALES) | {"state_empathy_total": "State empathy total"}
    for condition, frame in groups:
        for score in scores:
            values = frame[score]
            rows.append(
                {
                    "condition": condition,
                    "score": score,
                    "moderator": labels[score],
                    "n": int(values.notna().sum()),
                    "mean": float(values.mean()),
                    "standard_deviation": float(values.std(ddof=1)),
                    "median": float(values.median()),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                }
            )
    correlations = data.participants[scores].corr()
    correlation_rows = [
        {
            "score_1": first,
            "score_2": second,
            "pearson_r": float(correlations.loc[first, second]),
        }
        for first, second in combinations(scores, 2)
    ]
    return pd.DataFrame(rows), pd.DataFrame(correlation_rows)


def _emotion_model_tables(
    data: LoadedData,
    emotion_models: dict[str, GLMMResult],
    model_vectors: dict[
        str,
        tuple[
            dict[tuple[str, str], np.ndarray],
            dict[tuple[str, str], np.ndarray],
        ],
    ],
) -> dict[str, pd.DataFrame]:
    emotion_levels = list(data.audit["emotion_labels"])
    labels = dict(H5_SUBSCALES)
    overall_rows: list[dict[str, object]] = []
    condition_rows: list[dict[str, object]] = []
    emotion_rows: list[dict[str, object]] = []
    simple_rows: list[dict[str, object]] = []
    condition_pair_rows: list[dict[str, object]] = []
    emotion_pair_rows: list[dict[str, object]] = []

    for raw_score, moderator_label in H5_SUBSCALES:
        score = f"z_{raw_score}"
        model = emotion_models[raw_score]
        mean_vectors, slope_vectors = model_vectors[raw_score]

        all_slopes = [
            slope_vectors[(condition, emotion)]
            for condition in CONDITION_NAMES
            for emotion in emotion_levels
        ]
        statistic, degrees_freedom, p_value = _linear_wald(model, _equality_contrasts(all_slopes))
        overall_rows.append(
            {
                "moderator": moderator_label,
                "score": score,
                "test": "empathy_slopes_equal_across_all_60_emotion_condition_cells",
                "chi_square": statistic,
                "df": degrees_freedom,
                "p_value": p_value,
            }
        )

        reference_condition = CONDITION_NAMES[0]
        reference_emotion = emotion_levels[0]
        three_way_contrasts = [
            (
                slope_vectors[(condition, emotion)]
                - slope_vectors[(reference_condition, emotion)]
                - slope_vectors[(condition, reference_emotion)]
                + slope_vectors[(reference_condition, reference_emotion)]
            )
            for condition in CONDITION_NAMES[1:]
            for emotion in emotion_levels[1:]
        ]
        statistic, degrees_freedom, p_value = _linear_wald(model, three_way_contrasts)
        overall_rows.append(
            {
                "moderator": moderator_label,
                "score": score,
                "test": "condition_x_intended_emotion_x_empathy",
                "chi_square": statistic,
                "df": degrees_freedom,
                "p_value": p_value,
            }
        )

        for intended_emotion in emotion_levels:
            slopes = [slope_vectors[(condition, intended_emotion)] for condition in CONDITION_NAMES]
            statistic, degrees_freedom, p_value = _linear_wald(model, _equality_contrasts(slopes))
            condition_rows.append(
                {
                    "moderator": moderator_label,
                    "score": score,
                    "intended_emotion": intended_emotion,
                    "test": "empathy_slope_equal_across_five_conditions",
                    "chi_square": statistic,
                    "df": degrees_freedom,
                    "p_value": p_value,
                }
            )
            for first_condition, second_condition in combinations(CONDITION_NAMES, 2):
                first_slope = slope_vectors[(first_condition, intended_emotion)]
                second_slope = slope_vectors[(second_condition, intended_emotion)]
                slope_test = _linear_contrast(model, first_slope - second_slope)
                probability_test = _difference_between_probability_changes(
                    model,
                    mean_vectors[(first_condition, intended_emotion)],
                    first_slope,
                    mean_vectors[(second_condition, intended_emotion)],
                    second_slope,
                )
                condition_pair_rows.append(
                    {
                        "moderator": moderator_label,
                        "score": score,
                        "intended_emotion": intended_emotion,
                        "condition_1": first_condition,
                        "condition_2": second_condition,
                        "difference_in_log_odds_empathy_slopes": slope_test["estimate"],
                        "standard_error_log_odds": slope_test["standard_error"],
                        "ci95_low_log_odds": slope_test["ci95_low"],
                        "ci95_high_log_odds": slope_test["ci95_high"],
                        "ratio_of_empathy_odds_ratios": np.exp(slope_test["estimate"]),
                        "z": slope_test["z"],
                        "p_value": slope_test["p_value"],
                        "difference_in_accuracy_change_z_0_to_plus_1": (
                            probability_test["estimate"]
                        ),
                        "accuracy_difference_standard_error": probability_test["standard_error"],
                        "accuracy_difference_ci95_low": probability_test["ci95_low"],
                        "accuracy_difference_ci95_high": probability_test["ci95_high"],
                        "accuracy_scale_delta_method_p_value": probability_test["p_value"],
                    }
                )

        for condition in CONDITION_NAMES:
            slopes = [slope_vectors[(condition, emotion)] for emotion in emotion_levels]
            statistic, degrees_freedom, p_value = _linear_wald(model, _equality_contrasts(slopes))
            emotion_rows.append(
                {
                    "moderator": moderator_label,
                    "score": score,
                    "condition": condition,
                    "test": "empathy_slope_equal_across_12_intended_emotions",
                    "chi_square": statistic,
                    "df": degrees_freedom,
                    "p_value": p_value,
                }
            )
            for first_emotion, second_emotion in combinations(emotion_levels, 2):
                first_slope = slope_vectors[(condition, first_emotion)]
                second_slope = slope_vectors[(condition, second_emotion)]
                slope_test = _linear_contrast(model, first_slope - second_slope)
                probability_test = _difference_between_probability_changes(
                    model,
                    mean_vectors[(condition, first_emotion)],
                    first_slope,
                    mean_vectors[(condition, second_emotion)],
                    second_slope,
                )
                emotion_pair_rows.append(
                    {
                        "moderator": moderator_label,
                        "score": score,
                        "condition": condition,
                        "intended_emotion_1": first_emotion,
                        "intended_emotion_2": second_emotion,
                        "difference_in_log_odds_empathy_slopes": slope_test["estimate"],
                        "standard_error_log_odds": slope_test["standard_error"],
                        "ci95_low_log_odds": slope_test["ci95_low"],
                        "ci95_high_log_odds": slope_test["ci95_high"],
                        "ratio_of_empathy_odds_ratios": np.exp(slope_test["estimate"]),
                        "z": slope_test["z"],
                        "p_value": slope_test["p_value"],
                        "difference_in_accuracy_change_z_0_to_plus_1": (
                            probability_test["estimate"]
                        ),
                        "accuracy_difference_standard_error": probability_test["standard_error"],
                        "accuracy_difference_ci95_low": probability_test["ci95_low"],
                        "accuracy_difference_ci95_high": probability_test["ci95_high"],
                        "accuracy_scale_delta_method_p_value": probability_test["p_value"],
                    }
                )

        for condition in CONDITION_NAMES:
            for intended_emotion in emotion_levels:
                mean_vector = mean_vectors[(condition, intended_emotion)]
                slope_vector = slope_vectors[(condition, intended_emotion)]
                slope_test = _linear_contrast(model, slope_vector)
                predictions: dict[str, float] = {}
                for value, suffix in ((-1.0, "minus_1"), (0.0, "0"), (1.0, "plus_1")):
                    prediction = _probability_prediction(model, mean_vector + value * slope_vector)
                    predictions.update(
                        {
                            f"predicted_accuracy_z_{suffix}": prediction["probability"],
                            f"predicted_accuracy_z_{suffix}_ci95_low": prediction["ci95_low"],
                            f"predicted_accuracy_z_{suffix}_ci95_high": prediction["ci95_high"],
                        }
                    )
                change = _probability_change(model, mean_vector, slope_vector)
                critical_80 = CRITICAL_95 + float(stats.norm.ppf(0.80))
                critical_60 = float(stats.norm.ppf(1 - 0.05 / (2 * 60)) + stats.norm.ppf(0.80))
                critical_180 = float(stats.norm.ppf(1 - 0.05 / (2 * 180)) + stats.norm.ppf(0.80))
                simple_rows.append(
                    {
                        "moderator": moderator_label,
                        "score": score,
                        "condition": condition,
                        "intended_emotion": intended_emotion,
                        **predictions,
                        "empathy_slope_log_odds_per_sd": slope_test["estimate"],
                        "standard_error_log_odds": slope_test["standard_error"],
                        "ci95_low_log_odds": slope_test["ci95_low"],
                        "ci95_high_log_odds": slope_test["ci95_high"],
                        "odds_ratio_per_sd": np.exp(slope_test["estimate"]),
                        "odds_ratio_ci95_low": np.exp(slope_test["ci95_low"]),
                        "odds_ratio_ci95_high": np.exp(slope_test["ci95_high"]),
                        "z": slope_test["z"],
                        "p_value": slope_test["p_value"],
                        "accuracy_change_z_0_to_plus_1": change["estimate"],
                        "accuracy_change_standard_error": change["standard_error"],
                        "accuracy_change_ci95_low": change["ci95_low"],
                        "accuracy_change_ci95_high": change["ci95_high"],
                        "accuracy_scale_delta_method_p_value": change["p_value"],
                        "mde_80_single_test_log_odds": (critical_80 * slope_test["standard_error"]),
                        "mde_80_bonferroni_60_log_odds": (
                            critical_60 * slope_test["standard_error"]
                        ),
                        "mde_80_bonferroni_180_log_odds": (
                            critical_180 * slope_test["standard_error"]
                        ),
                        "prediction_type": (
                            "marginalized_over_participant_and_item_random_intercepts"
                        ),
                    }
                )

    overall = pd.DataFrame(overall_rows)
    overall["p_value_bh_within_test_across_3_subscales"] = overall.groupby("test")[
        "p_value"
    ].transform(_bh_adjust)

    condition_moderation = pd.DataFrame(condition_rows)
    _add_grouped_bh(
        condition_moderation,
        ["score"],
        "p_value",
        "p_value_bh_within_subscale_12",
    )
    condition_moderation["p_value_bh_all_36"] = _bh_adjust(condition_moderation["p_value"])

    emotion_moderation = pd.DataFrame(emotion_rows)
    _add_grouped_bh(
        emotion_moderation,
        ["score"],
        "p_value",
        "p_value_bh_within_subscale_5",
    )
    emotion_moderation["p_value_bh_all_15"] = _bh_adjust(emotion_moderation["p_value"])

    simple_effects = pd.DataFrame(simple_rows)
    _add_grouped_bh(
        simple_effects,
        ["score"],
        "p_value",
        "p_value_bh_within_subscale_60",
    )
    simple_effects["p_value_bh_all_180"] = _bh_adjust(simple_effects["p_value"])

    condition_pairs = pd.DataFrame(condition_pair_rows)
    _add_grouped_bh(
        condition_pairs,
        ["score", "intended_emotion"],
        "p_value",
        "p_value_bh_within_subscale_emotion_10",
    )
    _add_grouped_bh(
        condition_pairs,
        ["score"],
        "p_value",
        "p_value_bh_within_subscale_120",
    )
    condition_pairs["p_value_bh_all_360"] = _bh_adjust(condition_pairs["p_value"])

    emotion_pairs = pd.DataFrame(emotion_pair_rows)
    _add_grouped_bh(
        emotion_pairs,
        ["score", "condition"],
        "p_value",
        "p_value_bh_within_subscale_condition_66",
    )
    _add_grouped_bh(
        emotion_pairs,
        ["score"],
        "p_value",
        "p_value_bh_within_subscale_330",
    )
    emotion_pairs["p_value_bh_all_990"] = _bh_adjust(emotion_pairs["p_value"])

    condition_findings: list[dict[str, object]] = []
    for moderation in condition_moderation.itertuples(index=False):
        effects = simple_effects.loc[
            (simple_effects["score"] == moderation.score)
            & (simple_effects["intended_emotion"] == moderation.intended_emotion)
        ]
        pairs = condition_pairs.loc[
            (condition_pairs["score"] == moderation.score)
            & (condition_pairs["intended_emotion"] == moderation.intended_emotion)
        ]
        largest = effects.loc[effects["accuracy_change_z_0_to_plus_1"].abs().idxmax()]
        condition_findings.append(
            {
                **moderation._asdict(),
                "conditions_with_simple_effect_bh_all_180": ";".join(
                    effects.loc[effects["p_value_bh_all_180"] < 0.05, "condition"]
                ),
                "condition_pairs_bh_all_360": ";".join(
                    pairs.loc[pairs["p_value_bh_all_360"] < 0.05].apply(
                        lambda row: f"{row['condition_1']} vs {row['condition_2']}",
                        axis=1,
                    )
                ),
                "largest_absolute_simple_effect_condition": largest["condition"],
                "largest_absolute_accuracy_change_z_0_to_plus_1": largest[
                    "accuracy_change_z_0_to_plus_1"
                ],
            }
        )

    emotion_findings: list[dict[str, object]] = []
    for moderation in emotion_moderation.itertuples(index=False):
        effects = simple_effects.loc[
            (simple_effects["score"] == moderation.score)
            & (simple_effects["condition"] == moderation.condition)
        ]
        pairs = emotion_pairs.loc[
            (emotion_pairs["score"] == moderation.score)
            & (emotion_pairs["condition"] == moderation.condition)
        ]
        largest = effects.loc[effects["accuracy_change_z_0_to_plus_1"].abs().idxmax()]
        emotion_findings.append(
            {
                **moderation._asdict(),
                "emotions_with_simple_effect_bh_all_180": ";".join(
                    effects.loc[
                        effects["p_value_bh_all_180"] < 0.05,
                        "intended_emotion",
                    ]
                ),
                "emotion_pairs_bh_all_990": ";".join(
                    pairs.loc[pairs["p_value_bh_all_990"] < 0.05].apply(
                        lambda row: f"{row['intended_emotion_1']} vs {row['intended_emotion_2']}",
                        axis=1,
                    )
                ),
                "largest_absolute_simple_effect_emotion": largest["intended_emotion"],
                "largest_absolute_accuracy_change_z_0_to_plus_1": largest[
                    "accuracy_change_z_0_to_plus_1"
                ],
            }
        )

    effect_rows = []
    for score, effects in simple_effects.groupby("score"):
        absolute_changes = effects["accuracy_change_z_0_to_plus_1"].abs()
        effect_rows.append(
            {
                "moderator": labels[score.removeprefix("z_")],
                "score": score,
                "cell_count": len(effects),
                "mean_absolute_accuracy_change": float(absolute_changes.mean()),
                "median_absolute_accuracy_change": float(absolute_changes.median()),
                "maximum_absolute_accuracy_change": float(absolute_changes.max()),
                "cells_at_least_2_percentage_points": int((absolute_changes >= 0.02).sum()),
                "raw_p_below_05": int((effects["p_value"] < 0.05).sum()),
                "bh_within_subscale_below_05": int(
                    (effects["p_value_bh_within_subscale_60"] < 0.05).sum()
                ),
                "bh_all_180_below_05": int((effects["p_value_bh_all_180"] < 0.05).sum()),
                "median_mde_80_single_test_log_odds": float(
                    effects["mde_80_single_test_log_odds"].median()
                ),
                "median_mde_80_bonferroni_180_log_odds": float(
                    effects["mde_80_bonferroni_180_log_odds"].median()
                ),
            }
        )

    return {
        "h5_emotion_condition_overall_moderation.csv": overall,
        "h5_condition_moderation_by_emotion.csv": condition_moderation,
        "h5_emotion_moderation_within_condition.csv": emotion_moderation,
        "h5_empathy_simple_effects.csv": simple_effects,
        "h5_pairwise_conditions_by_emotion.csv": condition_pairs,
        "h5_pairwise_emotions_within_condition.csv": emotion_pairs,
        "h5_condition_by_emotion_findings.csv": pd.DataFrame(condition_findings),
        "h5_emotion_within_condition_findings.csv": pd.DataFrame(emotion_findings),
        "h5_effect_size_sensitivity.csv": pd.DataFrame(effect_rows),
    }


def analyze_h5_extended(
    data: LoadedData,
    total_result: AccuracyModerationResult,
) -> H5ExtendedResult:
    """Fit the three subscale models and saturated emotion-cell follow-ups."""
    subscale_results: dict[str, AccuracyModerationResult] = {}
    emotion_models: dict[str, GLMMResult] = {}
    model_vectors: dict[
        str,
        tuple[
            dict[tuple[str, str], np.ndarray],
            dict[tuple[str, str], np.ndarray],
        ],
    ] = {}
    emotion_levels = list(data.audit["emotion_labels"])

    for raw_score, moderator_label in H5_SUBSCALES:
        score = f"z_{raw_score}"
        subscale_results[raw_score] = fit_accuracy_moderation(
            data,
            hypothesis=f"H5-{raw_score}",
            score=score,
            moderator_label=moderator_label,
        )
        design, names, mean_vectors, slope_vectors = _make_emotion_condition_design(
            data.label_trials, score, emotion_levels
        )
        emotion_models[raw_score] = fit_crossed_glmm(
            data.label_trials["correct"],
            design,
            names,
            data.label_trials["participant_id"],
            data.label_trials["item_id"],
            family="binomial",
        )
        model_vectors[raw_score] = (mean_vectors, slope_vectors)

    subscale_tests = pd.concat(
        [result.test for result in subscale_results.values()], ignore_index=True
    )
    subscale_tests.insert(1, "analysis_scope", "exploratory_subscale")
    subscale_tests["p_value_bh_across_3_subscales"] = _bh_adjust(subscale_tests["p_value"])

    full_coefficients = []
    reduced_coefficients = []
    for raw_score, moderator_label in H5_SUBSCALES:
        result = subscale_results[raw_score]
        full = result.full_model.coefficient_table()
        full.insert(0, "score", f"z_{raw_score}")
        full.insert(0, "moderator", moderator_label)
        full_coefficients.append(full)
        reduced = result.reduced_model.coefficient_table()
        reduced.insert(0, "score", f"z_{raw_score}")
        reduced.insert(0, "moderator", moderator_label)
        reduced_coefficients.append(reduced)

    emotion_tables = _emotion_model_tables(data, emotion_models, model_vectors)
    descriptives, correlations = _empathy_descriptive_tables(data)

    coefficient_tables = []
    parameter_rows = []
    covariance_tables: dict[str, pd.DataFrame] = {}
    for raw_score, moderator_label in H5_SUBSCALES:
        model = emotion_models[raw_score]
        coefficients = model.coefficient_table()
        coefficients.insert(0, "score", f"z_{raw_score}")
        coefficients.insert(0, "moderator", moderator_label)
        coefficient_tables.append(coefficients)
        width = len(str(len(model.beta) - 1))
        parameter_ids = [f"b{index:0{width}d}" for index in range(len(model.beta))]
        parameter_rows.extend(
            {
                "moderator": moderator_label,
                "score": f"z_{raw_score}",
                "parameter_index": index,
                "parameter_id": parameter_id,
                "term": term,
            }
            for index, (parameter_id, term) in enumerate(zip(parameter_ids, model.names))
        )
        covariance = pd.DataFrame(model.covariance, columns=parameter_ids)
        covariance.insert(0, "parameter_id", parameter_ids)
        covariance_tables[f"h5_{raw_score}_emotion_condition_covariance.csv"] = covariance

    diagnostic_rows: list[dict[str, object]] = []
    model_groups = [
        ("state_empathy_total", "State empathy total", total_result),
        *[(raw_score, label, subscale_results[raw_score]) for raw_score, label in H5_SUBSCALES],
    ]
    for raw_score, label, result in model_groups:
        for suffix, model in (
            ("full", result.full_model),
            ("reduced", result.reduced_model),
        ):
            row = model_diagnostic_row(f"h5_{raw_score}_{suffix}", model)
            row.update(
                {
                    "analysis": "condition_moderation",
                    "moderator": label,
                    "score": f"z_{raw_score}",
                }
            )
            diagnostic_rows.append(row)
    for raw_score, label in H5_SUBSCALES:
        row = model_diagnostic_row(f"h5_{raw_score}_emotion_condition", emotion_models[raw_score])
        row.update(
            {
                "analysis": "exploratory_saturated_emotion_condition",
                "moderator": label,
                "score": f"z_{raw_score}",
            }
        )
        diagnostic_rows.append(row)

    tables = {
        "h5_test.csv": total_result.test,
        "h5_full_coefficients.csv": total_result.full_model.coefficient_table(),
        "h5_reduced_coefficients.csv": (total_result.reduced_model.coefficient_table()),
        "h5_subscale_moderation.csv": subscale_tests,
        "h5_subscale_full_coefficients.csv": pd.concat(full_coefficients, ignore_index=True),
        "h5_subscale_reduced_coefficients.csv": pd.concat(reduced_coefficients, ignore_index=True),
        "h5_empathy_descriptives.csv": descriptives,
        "h5_empathy_correlations.csv": correlations,
        "h5_emotion_condition_coefficients.csv": pd.concat(coefficient_tables, ignore_index=True),
        "h5_emotion_condition_parameter_map.csv": pd.DataFrame(parameter_rows),
        "h5_model_diagnostics.csv": pd.DataFrame(diagnostic_rows),
        **covariance_tables,
        **emotion_tables,
    }
    return H5ExtendedResult(
        total=total_result,
        subscales=subscale_results,
        emotion_models=emotion_models,
        tables=tables,
    )
