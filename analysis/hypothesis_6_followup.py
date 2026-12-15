"""Exploratory intended-emotion and within-condition follow-ups for H6."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from analysis.hypothesis_5_followup import (
    CRITICAL_95,
    _add_grouped_bh,
    _difference_between_probability_changes,
    _equality_contrasts,
    _linear_contrast,
    _linear_wald,
    _make_emotion_condition_design,
    _probability_change,
    _probability_prediction,
)
from analysis.protocol_analysis_shared import (
    AccuracyModerationResult,
    GLMMResult,
    _bh_adjust,
    fit_crossed_glmm,
    model_diagnostic_row,
)
from analysis.protocol_data import CONDITION_NAMES, LoadedData

MODERATOR_LABEL = "Alexithymia"
RAW_SCORE = "alexithymia_total"
STANDARDIZED_SCORE = "z_alexithymia_total"


@dataclass
class H6ExtendedResult:
    """Original H6 plus one saturated emotion-by-condition model."""

    confirmatory: AccuracyModerationResult
    emotion_model: GLMMResult
    tables: dict[str, pd.DataFrame]


def _descriptive_table(data: LoadedData) -> pd.DataFrame:
    groups = [("all", data.participants)] + [
        (condition, data.participants.loc[data.participants["condition"] == condition])
        for condition in CONDITION_NAMES
    ]
    rows = []
    for condition, frame in groups:
        values = frame[RAW_SCORE]
        rows.append(
            {
                "condition": condition,
                "score": RAW_SCORE,
                "moderator": MODERATOR_LABEL,
                "n": int(values.notna().sum()),
                "mean": float(values.mean()),
                "standard_deviation": float(values.std(ddof=1)),
                "median": float(values.median()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


def _moderation_row(
    model: GLMMResult,
    vectors: Sequence[np.ndarray],
    *,
    test: str,
    **labels: object,
) -> dict[str, object]:
    statistic, degrees_freedom, p_value = _linear_wald(model, _equality_contrasts(vectors))
    return {
        "moderator": MODERATOR_LABEL,
        "score": STANDARDIZED_SCORE,
        **labels,
        "test": test,
        "chi_square": statistic,
        "df": degrees_freedom,
        "p_value": p_value,
    }


def analyze_h6_extended(
    data: LoadedData,
    confirmatory_result: AccuracyModerationResult,
) -> H6ExtendedResult:
    """Fit H6's saturated emotion-cell model and build all follow-up tables."""
    emotion_levels = list(data.audit["emotion_labels"])
    design, names, mean_vectors, slope_vectors = _make_emotion_condition_design(
        data.label_trials, STANDARDIZED_SCORE, emotion_levels
    )
    model = fit_crossed_glmm(
        data.label_trials["correct"],
        design,
        names,
        data.label_trials["participant_id"],
        data.label_trials["item_id"],
        family="binomial",
    )

    all_slopes = [
        slope_vectors[(condition, emotion)]
        for condition in CONDITION_NAMES
        for emotion in emotion_levels
    ]
    overall_rows = [
        _moderation_row(
            model,
            all_slopes,
            test="alexithymia_slopes_equal_across_all_60_emotion_condition_cells",
        )
    ]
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
            "moderator": MODERATOR_LABEL,
            "score": STANDARDIZED_SCORE,
            "test": "condition_x_intended_emotion_x_alexithymia",
            "chi_square": statistic,
            "df": degrees_freedom,
            "p_value": p_value,
        }
    )

    condition_rows: list[dict[str, object]] = []
    emotion_rows: list[dict[str, object]] = []
    simple_rows: list[dict[str, object]] = []
    condition_pair_rows: list[dict[str, object]] = []
    emotion_pair_rows: list[dict[str, object]] = []

    for intended_emotion in emotion_levels:
        condition_rows.append(
            _moderation_row(
                model,
                [slope_vectors[(condition, intended_emotion)] for condition in CONDITION_NAMES],
                test="alexithymia_slope_equal_across_five_conditions",
                intended_emotion=intended_emotion,
            )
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
                    "moderator": MODERATOR_LABEL,
                    "score": STANDARDIZED_SCORE,
                    "intended_emotion": intended_emotion,
                    "condition_1": first_condition,
                    "condition_2": second_condition,
                    "difference_in_log_odds_alexithymia_slopes": slope_test["estimate"],
                    "standard_error_log_odds": slope_test["standard_error"],
                    "ci95_low_log_odds": slope_test["ci95_low"],
                    "ci95_high_log_odds": slope_test["ci95_high"],
                    "ratio_of_alexithymia_odds_ratios": np.exp(slope_test["estimate"]),
                    "z": slope_test["z"],
                    "p_value": slope_test["p_value"],
                    "difference_in_accuracy_change_z_0_to_plus_1": (probability_test["estimate"]),
                    "accuracy_difference_standard_error": probability_test["standard_error"],
                    "accuracy_difference_ci95_low": probability_test["ci95_low"],
                    "accuracy_difference_ci95_high": probability_test["ci95_high"],
                    "accuracy_scale_delta_method_p_value": probability_test["p_value"],
                }
            )

    for condition in CONDITION_NAMES:
        emotion_rows.append(
            _moderation_row(
                model,
                [slope_vectors[(condition, emotion)] for emotion in emotion_levels],
                test="alexithymia_slope_equal_across_12_intended_emotions",
                condition=condition,
            )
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
                    "moderator": MODERATOR_LABEL,
                    "score": STANDARDIZED_SCORE,
                    "condition": condition,
                    "intended_emotion_1": first_emotion,
                    "intended_emotion_2": second_emotion,
                    "difference_in_log_odds_alexithymia_slopes": slope_test["estimate"],
                    "standard_error_log_odds": slope_test["standard_error"],
                    "ci95_low_log_odds": slope_test["ci95_low"],
                    "ci95_high_log_odds": slope_test["ci95_high"],
                    "ratio_of_alexithymia_odds_ratios": np.exp(slope_test["estimate"]),
                    "z": slope_test["z"],
                    "p_value": slope_test["p_value"],
                    "difference_in_accuracy_change_z_0_to_plus_1": (probability_test["estimate"]),
                    "accuracy_difference_standard_error": probability_test["standard_error"],
                    "accuracy_difference_ci95_low": probability_test["ci95_low"],
                    "accuracy_difference_ci95_high": probability_test["ci95_high"],
                    "accuracy_scale_delta_method_p_value": probability_test["p_value"],
                }
            )

    critical_80 = CRITICAL_95 + float(stats.norm.ppf(0.80))
    critical_60 = float(stats.norm.ppf(1 - 0.05 / (2 * 60)) + stats.norm.ppf(0.80))
    for condition in CONDITION_NAMES:
        for intended_emotion in emotion_levels:
            mean_vector = mean_vectors[(condition, intended_emotion)]
            slope_vector = slope_vectors[(condition, intended_emotion)]
            slope_test = _linear_contrast(model, slope_vector)
            predictions: dict[str, float] = {}
            for value, suffix in (
                (-1.0, "minus_1"),
                (0.0, "0"),
                (1.0, "plus_1"),
            ):
                prediction = _probability_prediction(model, mean_vector + value * slope_vector)
                predictions.update(
                    {
                        f"predicted_accuracy_z_{suffix}": prediction["probability"],
                        f"predicted_accuracy_z_{suffix}_ci95_low": prediction["ci95_low"],
                        f"predicted_accuracy_z_{suffix}_ci95_high": prediction["ci95_high"],
                    }
                )
            change = _probability_change(model, mean_vector, slope_vector)
            simple_rows.append(
                {
                    "moderator": MODERATOR_LABEL,
                    "score": STANDARDIZED_SCORE,
                    "condition": condition,
                    "intended_emotion": intended_emotion,
                    **predictions,
                    "alexithymia_slope_log_odds_per_sd": slope_test["estimate"],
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
                    "mde_80_bonferroni_60_log_odds": (critical_60 * slope_test["standard_error"]),
                    "prediction_type": ("marginalized_over_participant_and_item_random_intercepts"),
                }
            )

    overall = pd.DataFrame(overall_rows)
    condition_moderation = pd.DataFrame(condition_rows)
    condition_moderation["p_value_bh_all_12"] = _bh_adjust(condition_moderation["p_value"])
    emotion_moderation = pd.DataFrame(emotion_rows)
    emotion_moderation["p_value_bh_all_5"] = _bh_adjust(emotion_moderation["p_value"])
    simple_effects = pd.DataFrame(simple_rows)
    simple_effects["p_value_bh_all_60"] = _bh_adjust(simple_effects["p_value"])

    condition_pairs = pd.DataFrame(condition_pair_rows)
    _add_grouped_bh(
        condition_pairs,
        ["intended_emotion"],
        "p_value",
        "p_value_bh_within_emotion_10",
    )
    condition_pairs["p_value_bh_all_120"] = _bh_adjust(condition_pairs["p_value"])

    emotion_pairs = pd.DataFrame(emotion_pair_rows)
    _add_grouped_bh(
        emotion_pairs,
        ["condition"],
        "p_value",
        "p_value_bh_within_condition_66",
    )
    emotion_pairs["p_value_bh_all_330"] = _bh_adjust(emotion_pairs["p_value"])

    condition_findings: list[dict[str, object]] = []
    for moderation in condition_moderation.itertuples(index=False):
        effects = simple_effects.loc[
            simple_effects["intended_emotion"] == moderation.intended_emotion
        ]
        pairs = condition_pairs.loc[
            condition_pairs["intended_emotion"] == moderation.intended_emotion
        ]
        largest = effects.loc[effects["accuracy_change_z_0_to_plus_1"].abs().idxmax()]
        condition_findings.append(
            {
                **moderation._asdict(),
                "conditions_with_simple_effect_bh_all_60": ";".join(
                    effects.loc[effects["p_value_bh_all_60"] < 0.05, "condition"]
                ),
                "condition_pairs_bh_all_120": ";".join(
                    pairs.loc[pairs["p_value_bh_all_120"] < 0.05].apply(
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
        effects = simple_effects.loc[simple_effects["condition"] == moderation.condition]
        pairs = emotion_pairs.loc[emotion_pairs["condition"] == moderation.condition]
        largest = effects.loc[effects["accuracy_change_z_0_to_plus_1"].abs().idxmax()]
        emotion_findings.append(
            {
                **moderation._asdict(),
                "emotions_with_simple_effect_bh_all_60": ";".join(
                    effects.loc[
                        effects["p_value_bh_all_60"] < 0.05,
                        "intended_emotion",
                    ]
                ),
                "emotion_pairs_bh_all_330": ";".join(
                    pairs.loc[pairs["p_value_bh_all_330"] < 0.05].apply(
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

    absolute_changes = simple_effects["accuracy_change_z_0_to_plus_1"].abs()
    effect_sizes = pd.DataFrame(
        [
            {
                "moderator": MODERATOR_LABEL,
                "score": STANDARDIZED_SCORE,
                "cell_count": len(simple_effects),
                "mean_absolute_accuracy_change": float(absolute_changes.mean()),
                "median_absolute_accuracy_change": float(absolute_changes.median()),
                "maximum_absolute_accuracy_change": float(absolute_changes.max()),
                "cells_at_least_2_percentage_points": int((absolute_changes >= 0.02).sum()),
                "raw_p_below_05": int((simple_effects["p_value"] < 0.05).sum()),
                "bh_all_60_below_05": int((simple_effects["p_value_bh_all_60"] < 0.05).sum()),
                "median_mde_80_single_test_log_odds": float(
                    simple_effects["mde_80_single_test_log_odds"].median()
                ),
                "median_mde_80_bonferroni_60_log_odds": float(
                    simple_effects["mde_80_bonferroni_60_log_odds"].median()
                ),
            }
        ]
    )

    coefficients = model.coefficient_table()
    coefficients.insert(0, "score", STANDARDIZED_SCORE)
    coefficients.insert(0, "moderator", MODERATOR_LABEL)
    width = len(str(len(model.beta) - 1))
    parameter_ids = [f"b{index:0{width}d}" for index in range(len(model.beta))]
    parameter_map = pd.DataFrame(
        [
            {
                "moderator": MODERATOR_LABEL,
                "score": STANDARDIZED_SCORE,
                "parameter_index": index,
                "parameter_id": parameter_id,
                "term": term,
            }
            for index, (parameter_id, term) in enumerate(zip(parameter_ids, model.names))
        ]
    )
    covariance = pd.DataFrame(model.covariance, columns=parameter_ids)
    covariance.insert(0, "parameter_id", parameter_ids)

    diagnostic_rows = []
    for suffix, fitted_model in (
        ("full", confirmatory_result.full_model),
        ("reduced", confirmatory_result.reduced_model),
    ):
        row = model_diagnostic_row(f"h6_{suffix}", fitted_model)
        row.update(
            {
                "analysis": "condition_moderation",
                "moderator": MODERATOR_LABEL,
                "score": STANDARDIZED_SCORE,
            }
        )
        diagnostic_rows.append(row)
    row = model_diagnostic_row("h6_emotion_condition", model)
    row.update(
        {
            "analysis": "exploratory_saturated_emotion_condition",
            "moderator": MODERATOR_LABEL,
            "score": STANDARDIZED_SCORE,
        }
    )
    diagnostic_rows.append(row)

    tables = {
        "h6_test.csv": confirmatory_result.test,
        "h6_full_coefficients.csv": (confirmatory_result.full_model.coefficient_table()),
        "h6_reduced_coefficients.csv": (confirmatory_result.reduced_model.coefficient_table()),
        "h6_alexithymia_descriptives.csv": _descriptive_table(data),
        "h6_emotion_condition_overall_moderation.csv": overall,
        "h6_condition_moderation_by_emotion.csv": condition_moderation,
        "h6_emotion_moderation_within_condition.csv": emotion_moderation,
        "h6_alexithymia_simple_effects.csv": simple_effects,
        "h6_pairwise_conditions_by_emotion.csv": condition_pairs,
        "h6_pairwise_emotions_within_condition.csv": emotion_pairs,
        "h6_condition_by_emotion_findings.csv": pd.DataFrame(condition_findings),
        "h6_emotion_within_condition_findings.csv": pd.DataFrame(emotion_findings),
        "h6_effect_size_sensitivity.csv": effect_sizes,
        "h6_emotion_condition_coefficients.csv": coefficients,
        "h6_emotion_condition_parameter_map.csv": parameter_map,
        "h6_emotion_condition_covariance.csv": covariance,
        "h6_model_diagnostics.csv": pd.DataFrame(diagnostic_rows),
    }
    return H6ExtendedResult(
        confirmatory=confirmatory_result,
        emotion_model=model,
        tables=tables,
    )
