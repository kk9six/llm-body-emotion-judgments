"""H7: relate stimulus ambiguity to trial-level decision uncertainty."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import special

from analysis.protocol_analysis_shared import (
    ALPHA,
    GLMMResult,
    LMMResult,
    _bh_adjust,
    _factor_dummies,
    fit_crossed_glmm,
    fit_crossed_lmm,
)
from analysis.protocol_data import CONDITION_NAMES, LoadedData, zscore


def _ambiguity_metrics(
    counts: np.ndarray,
    label_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate normalized entropy, modal disagreement, and pairwise agreement."""
    n_raters = counts.sum(axis=1)
    if np.any(n_raters < 2):
        raise ValueError("Every ambiguity cell must contain at least two ratings")
    probabilities = counts / n_raters[:, None]
    entropy = -np.sum(special.xlogy(probabilities, probabilities), axis=1) / math.log(label_count)
    disagreement = 1 - probabilities.max(axis=1)
    agreement = np.sum(counts * (counts - 1), axis=1) / (n_raters * (n_raters - 1))
    return entropy, disagreement, agreement


def compute_ambiguity(
    data: LoadedData,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Estimate pooled and condition-specific ambiguity, including LOO trial values."""
    labels = data.audit["emotion_labels"]
    label_lookup = {value: index for index, value in enumerate(labels)}
    frame = data.label_trials.copy()
    item_levels = sorted(frame["item_id"].unique().tolist())
    item_lookup = {value: index for index, value in enumerate(item_levels)}
    condition_lookup = {value: index for index, value in enumerate(CONDITION_NAMES)}
    unknown_conditions = sorted(set(frame["condition"]).difference(condition_lookup))
    if unknown_conditions:
        raise ValueError(f"Unknown H7 conditions: {unknown_conditions}")
    item_code = frame["item_id"].map(item_lookup).to_numpy(dtype=int)
    condition_code = frame["condition"].map(condition_lookup).to_numpy(dtype=int)
    selected_code = frame["selected_emotion"].map(label_lookup).to_numpy(dtype=int)

    # Pooled ambiguity treats ambiguity as a format-general stimulus property.
    counts = np.zeros((len(item_levels), len(labels)), dtype=int)
    np.add.at(counts, (item_code, selected_code), 1)
    n_raters = counts.sum(axis=1)
    entropy, disagreement, agreement = _ambiguity_metrics(counts, len(labels))
    pooled_table = pd.DataFrame(
        {
            "item_id": item_levels,
            "n_raters": n_raters,
            "label_entropy_normalized": entropy,
            "disagreement_rate": disagreement,
            "pairwise_interrater_consistency": agreement,
        }
    )
    item_metadata = (
        frame[
            [
                "item_id",
                "trial_id",
                "intended_emotion",
                "performer_id",
                "scenario_id",
                "source_recognition_accuracy",
            ]
        ]
        .drop_duplicates("item_id")
        .set_index("item_id")
    )
    pooled_table = pooled_table.join(item_metadata, on="item_id")

    # Primary ambiguity matches the information available in each presentation condition.
    condition_counts = np.zeros((len(item_levels), len(CONDITION_NAMES), len(labels)), dtype=int)
    np.add.at(condition_counts, (item_code, condition_code, selected_code), 1)
    flat_condition_counts = condition_counts.reshape(-1, len(labels))
    condition_n_raters = flat_condition_counts.sum(axis=1)
    condition_entropy, condition_disagreement, condition_agreement = _ambiguity_metrics(
        flat_condition_counts, len(labels)
    )
    condition_table = pd.DataFrame(
        {
            "item_id": np.repeat(item_levels, len(CONDITION_NAMES)),
            "condition": np.tile(CONDITION_NAMES, len(item_levels)),
            "n_raters": condition_n_raters,
            "label_entropy_normalized": condition_entropy,
            "disagreement_rate": condition_disagreement,
            "pairwise_interrater_consistency": condition_agreement,
        }
    ).join(item_metadata, on="item_id")

    # Remove the focal participant's own response from the pooled estimate.
    loo_counts = counts[item_code].astype(float)
    loo_counts[np.arange(len(frame)), selected_code] -= 1
    loo_entropy, loo_disagreement, loo_agreement = _ambiguity_metrics(loo_counts, len(labels))
    frame["ambiguity_entropy_pooled_loo"] = loo_entropy
    frame["ambiguity_disagreement_pooled_loo"] = loo_disagreement
    frame["interrater_consistency_pooled_loo"] = loo_agreement

    # Remove the focal participant's response within their item-by-condition cell.
    condition_loo_counts = condition_counts[item_code, condition_code].astype(float)
    condition_loo_counts[np.arange(len(frame)), selected_code] -= 1
    condition_loo_entropy, condition_loo_disagreement, condition_loo_agreement = _ambiguity_metrics(
        condition_loo_counts, len(labels)
    )
    frame["ambiguity_entropy_condition_loo"] = condition_loo_entropy
    frame["ambiguity_disagreement_condition_loo"] = condition_loo_disagreement
    frame["interrater_consistency_condition_loo"] = condition_loo_agreement

    ambiguity_columns = [
        "ambiguity_entropy_condition_loo",
        "ambiguity_disagreement_condition_loo",
        "interrater_consistency_condition_loo",
        "ambiguity_entropy_pooled_loo",
        "ambiguity_disagreement_pooled_loo",
        "interrater_consistency_pooled_loo",
    ]
    ambiguity_lookup = frame.set_index(["participant_id", "item_id"])[ambiguity_columns]
    grid = data.grid_trials.join(
        ambiguity_lookup,
        on=["participant_id", "item_id"],
        validate="one_to_one",
    )

    # If a participant is missing a label response but has a grid response, use the
    # full-sample cell estimate because there is no self-rating to remove.
    pooled_lookup = pooled_table.set_index("item_id")
    grid["ambiguity_entropy_pooled_loo"] = grid["ambiguity_entropy_pooled_loo"].fillna(
        grid["item_id"].map(pooled_lookup["label_entropy_normalized"])
    )
    grid["ambiguity_disagreement_pooled_loo"] = grid["ambiguity_disagreement_pooled_loo"].fillna(
        grid["item_id"].map(pooled_lookup["disagreement_rate"])
    )
    grid["interrater_consistency_pooled_loo"] = grid["interrater_consistency_pooled_loo"].fillna(
        grid["item_id"].map(pooled_lookup["pairwise_interrater_consistency"])
    )

    condition_fallback = condition_table.set_index(["item_id", "condition"])[
        [
            "label_entropy_normalized",
            "disagreement_rate",
            "pairwise_interrater_consistency",
        ]
    ].rename(
        columns={
            "label_entropy_normalized": "condition_entropy_full",
            "disagreement_rate": "condition_disagreement_full",
            "pairwise_interrater_consistency": "condition_consistency_full",
        }
    )
    grid = grid.join(condition_fallback, on=["item_id", "condition"], validate="many_to_one")
    grid["ambiguity_entropy_condition_loo"] = grid["ambiguity_entropy_condition_loo"].fillna(
        grid["condition_entropy_full"]
    )
    grid["ambiguity_disagreement_condition_loo"] = grid[
        "ambiguity_disagreement_condition_loo"
    ].fillna(grid["condition_disagreement_full"])
    grid["interrater_consistency_condition_loo"] = grid[
        "interrater_consistency_condition_loo"
    ].fillna(grid["condition_consistency_full"])
    grid = grid.drop(
        columns=[
            "condition_entropy_full",
            "condition_disagreement_full",
            "condition_consistency_full",
        ]
    )
    return condition_table, pooled_table, frame, grid


def _make_h7_design(frame: pd.DataFrame, ambiguity_column: str) -> tuple[np.ndarray, list[str]]:
    condition, condition_names = _factor_dummies(frame["condition"], CONDITION_NAMES, "condition")
    trial_order = zscore(frame["trial_order"]).to_numpy(dtype=float)
    response_mode_index = frame["response_mode_index"].to_numpy(dtype=float) - 0.5
    ambiguity = frame[ambiguity_column].to_numpy(dtype=float)
    x = np.column_stack(
        [
            np.ones(len(frame)),
            ambiguity,
            condition,
            trial_order,
            response_mode_index,
        ]
    )
    names = [
        "intercept",
        ambiguity_column,
        *condition_names,
        "z_trial_order",
        "response_mode_index_centered",
    ]
    return x, names


def _fit_h7_predictor(
    labels: pd.DataFrame,
    grids: pd.DataFrame,
    long_break_ms: float,
    predictor: str,
    ambiguity_scope: str,
    is_primary: bool,
) -> tuple[list[dict[str, object]], dict[str, GLMMResult | LMMResult], int]:
    """Fit the three H7 outcomes for one ambiguity definition."""
    result_rows: list[dict[str, object]] = []
    models: dict[str, GLMMResult | LMMResult] = {}
    row_metadata = {
        "analysis_role": "primary" if is_primary else "sensitivity",
        "ambiguity_scope": ambiguity_scope,
        "is_primary": is_primary,
    }

    answer_x, answer_names = _make_h7_design(labels, predictor)
    answer_model = fit_crossed_glmm(
        labels["answer_changes"],
        answer_x,
        answer_names,
        labels["participant_id"],
        labels["item_id"],
        family="negative_binomial",
    )
    models[f"{ambiguity_scope}_answer_changes"] = answer_model
    answer_table = answer_model.coefficient_table().set_index("term")
    answer_row = answer_table.loc[predictor]
    result_rows.append(
        {
            **row_metadata,
            "outcome": "answer_changes",
            "model": "negative_binomial_crossed_random_intercepts",
            "predictor": predictor,
            "estimate": answer_row["estimate_log_scale"],
            "standard_error": answer_row["standard_error"],
            "effect_ratio": answer_row["ratio"],
            "effect_ratio_ci95_low": answer_row["ratio_ci95_low"],
            "effect_ratio_ci95_high": answer_row["ratio_ci95_high"],
            "z": answer_row["z"],
            "p_value": answer_row["p_value"],
            "n": len(labels),
        }
    )

    rt_frame = labels.loc[labels["rt_ms"].between(1, long_break_ms, inclusive="both")].copy()
    rt_frame["log_rt_seconds"] = np.log(rt_frame["rt_ms"] / 1000)
    rt_x, rt_names = _make_h7_design(rt_frame, predictor)
    rt_model = fit_crossed_lmm(
        rt_frame["log_rt_seconds"],
        rt_x,
        rt_names,
        rt_frame["participant_id"],
        rt_frame["item_id"],
        reml=True,
    )
    models[f"{ambiguity_scope}_response_time"] = rt_model
    rt_table = rt_model.coefficient_table().set_index("term")
    rt_row = rt_table.loc[predictor]
    result_rows.append(
        {
            **row_metadata,
            "outcome": "log_response_time_seconds",
            "model": "linear_crossed_random_intercepts",
            "predictor": predictor,
            "estimate": rt_row["estimate"],
            "standard_error": rt_row["standard_error"],
            "effect_ratio": math.exp(rt_row["estimate"]),
            "effect_ratio_ci95_low": math.exp(rt_row["ci95_low"]),
            "effect_ratio_ci95_high": math.exp(rt_row["ci95_high"]),
            "z": rt_row["z"],
            "p_value": rt_row["p_value"],
            "n": len(rt_frame),
        }
    )

    grid_x, grid_names = _make_h7_design(grids, predictor)
    grid_negative_binomial = fit_crossed_glmm(
        grids["extra_grid_clicks"],
        grid_x,
        grid_names,
        grids["participant_id"],
        grids["item_id"],
        family="negative_binomial",
    )
    if grid_negative_binomial.dispersion is not None and grid_negative_binomial.dispersion < 0.01:
        grid_model = fit_crossed_glmm(
            grids["extra_grid_clicks"],
            grid_x,
            grid_names,
            grids["participant_id"],
            grids["item_id"],
            family="poisson",
        )
    else:
        grid_model = grid_negative_binomial
    models[f"{ambiguity_scope}_extra_grid_clicks"] = grid_model
    grid_table = grid_model.coefficient_table().set_index("term")
    grid_row = grid_table.loc[predictor]
    result_rows.append(
        {
            **row_metadata,
            "outcome": "extra_affective_grid_clicks",
            "model": f"{grid_model.family}_crossed_random_intercepts",
            "predictor": predictor,
            "estimate": grid_row["estimate_log_scale"],
            "standard_error": grid_row["standard_error"],
            "effect_ratio": grid_row["ratio"],
            "effect_ratio_ci95_low": grid_row["ratio_ci95_low"],
            "effect_ratio_ci95_high": grid_row["ratio_ci95_high"],
            "z": grid_row["z"],
            "p_value": grid_row["p_value"],
            "n": len(grids),
        }
    )
    return result_rows, models, len(labels) - len(rt_frame)


def analyze_h7(
    data: LoadedData,
    long_break_ms: float,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, GLMMResult | LMMResult],
]:
    condition_table, pooled_table, labels, grids = compute_ambiguity(data)
    models: dict[str, GLMMResult | LMMResult] = {}
    result_rows: list[dict[str, object]] = []
    rt_excluded = 0
    for ambiguity_scope, predictor, is_primary in (
        ("condition_specific", "ambiguity_entropy_condition_loo", True),
        ("pooled", "ambiguity_entropy_pooled_loo", False),
    ):
        rows, fitted_models, excluded = _fit_h7_predictor(
            labels,
            grids,
            long_break_ms,
            predictor,
            ambiguity_scope,
            is_primary,
        )
        result_rows.extend(rows)
        models.update(fitted_models)
        rt_excluded = excluded

    results = pd.DataFrame(result_rows)
    results["p_value_bh_three_uncertainty_outcomes"] = results.groupby(
        "ambiguity_scope", sort=False
    )["p_value"].transform(lambda values: _bh_adjust(values))
    results["positive_association"] = results["estimate"] > 0
    results["association_at_alpha_05"] = results["positive_association"] & (
        results["p_value"] < ALPHA
    )
    results["supports_h7_at_alpha_05"] = results["is_primary"] & results["association_at_alpha_05"]
    results["rt_excluded_above_long_break_threshold"] = rt_excluded
    return condition_table, pooled_table, labels, grids, results, models
