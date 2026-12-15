"""H4: test Big Five moderation across the five presentation conditions."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from analysis import TIPI_TRAITS
from analysis.protocol_analysis_shared import (
    LMMResult,
    MultinomialResult,
    _bh_adjust,
    _factor_dummies,
    _wald_test,
    fit_clustered_multinomial,
    fit_crossed_lmm,
)
from analysis.protocol_data import CONDITION_NAMES, LoadedData


def _make_h4_design(
    frame: pd.DataFrame, emotion_levels: Sequence[str]
) -> tuple[np.ndarray, list[str], dict[str, list[int]]]:
    intended, intended_names = _factor_dummies(
        frame["intended_emotion"], emotion_levels, "intended"
    )  # n_trials x (n_emotions - 1)
    condition, condition_names = _factor_dummies(frame["condition"], CONDITION_NAMES, "condition")
    trait = frame[[f"z_{name}" for name in TIPI_TRAITS]].to_numpy(dtype=float)
    trait_names = [f"z_{name}" for name in TIPI_TRAITS]
    columns = [
        np.ones((len(frame), 1)),
        intended,
        condition,
        trait,
    ]  # 1 + (n_emotions - 1) + n_conditions + n_traits = 1 + 11 + 4 + 5 = 21
    names = ["intercept", *intended_names, *condition_names, *trait_names]

    interaction_indices: dict[str, list[int]] = {}
    for trait_index, trait_name in enumerate(TIPI_TRAITS):
        interaction = condition * trait[:, trait_index, None]
        start = len(names)
        interaction_names = [
            f"{condition_name}:z_{trait_name}" for condition_name in condition_names
        ]
        columns.append(interaction)
        names.extend(interaction_names)
        interaction_indices[trait_name] = list(range(start, start + len(interaction_names)))
    return np.column_stack(columns), names, interaction_indices


def analyze_h4(
    data: LoadedData,
) -> tuple[
    MultinomialResult,
    pd.DataFrame,
    LMMResult,
    pd.DataFrame,
    LMMResult,
    pd.DataFrame,
]:
    emotions = data.audit["emotion_labels"]
    label_x, label_names, interaction_indices = _make_h4_design(data.label_trials, emotions)
    selected_emotions = [*emotions[1:], emotions[0]]
    multinomial = fit_clustered_multinomial(
        data.label_trials,
        label_x,
        label_names,
        "selected_emotion",
        selected_emotions,
    )
    assert multinomial.reference_outcome == emotions[0] == "anger"
    flat_beta = multinomial.beta.ravel()  # 41 * 11
    n_logits = len(emotions) - 1
    multinomial_rows = []
    for trait_name, feature_indices in interaction_indices.items():
        parameter_indices = [
            feature_index * n_logits + outcome_index
            for feature_index in feature_indices
            for outcome_index in range(n_logits)
        ]  # 4 conditions * 11 emotions = 44
        statistic, degrees_freedom, p_value = _wald_test(
            flat_beta, multinomial.covariance, parameter_indices
        )
        multinomial_rows.append(
            {
                "trait": trait_name,
                "test": "condition_x_trait_all_nonreference_logits",
                "chi_square": statistic,
                "df": degrees_freedom,
                "p_value": p_value,
                "model": "multinomial_logit_two_way_cluster_robust",
                "reference_selected_emotion": multinomial.reference_outcome,
            }
        )
    multinomial_tests = pd.DataFrame(multinomial_rows)
    multinomial_tests["p_value_bh_h4_labels"] = _bh_adjust(multinomial_tests["p_value"])

    grid_x, grid_names, grid_interactions = _make_h4_design(data.grid_trials, emotions)
    lmm_results: list[LMMResult] = []
    test_tables: list[pd.DataFrame] = []
    for outcome in ("valence", "arousal"):
        model = fit_crossed_lmm(
            data.grid_trials[outcome],
            grid_x,
            grid_names,
            data.grid_trials["participant_id"],
            data.grid_trials["item_id"],
            reml=True,
        )
        rows = []
        for trait_name, indices in grid_interactions.items():
            statistic, degrees_freedom, p_value = _wald_test(model.beta, model.covariance, indices)
            rows.append(
                {
                    "outcome": outcome,
                    "trait": trait_name,
                    "test": "condition_x_trait",
                    "chi_square": statistic,
                    "df": degrees_freedom,
                    "p_value": p_value,
                }
            )
        table = pd.DataFrame(rows)
        table["p_value_bh_within_outcome"] = _bh_adjust(table["p_value"])
        lmm_results.append(model)
        test_tables.append(table)
    return (
        multinomial,
        multinomial_tests,
        lmm_results[0],
        test_tables[0],
        lmm_results[1],
        test_tables[1],
    )


def multinomial_coefficient_table(model: MultinomialResult) -> pd.DataFrame:
    """Expand the H4 multinomial coefficient matrix into a long table."""
    rows: list[dict[str, object]] = []
    standard_errors = np.sqrt(np.clip(np.diag(model.covariance), 0, np.inf)).reshape(
        model.beta.shape
    )
    for feature_index, feature in enumerate(model.feature_names):
        for outcome_index, outcome in enumerate(model.outcome_levels):
            estimate = model.beta[feature_index, outcome_index]
            standard_error = standard_errors[feature_index, outcome_index]
            z_value = estimate / standard_error
            rows.append(
                {
                    "term": feature,
                    "selected_emotion_logit": outcome,
                    "reference_selected_emotion": model.reference_outcome,
                    "estimate": estimate,
                    "standard_error_two_way_cluster": standard_error,
                    "z": z_value,
                    "p_value": 2 * stats.norm.sf(abs(z_value)),
                }
            )
    return pd.DataFrame(rows)


def multinomial_covariance_tables(
    model: MultinomialResult,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a parameter map and the full cluster-robust covariance matrix."""
    width = len(str(model.beta.size - 1))
    parameter_rows = []
    for feature_index, feature in enumerate(model.feature_names):
        for outcome_index, outcome in enumerate(model.outcome_levels):
            index = feature_index * len(model.outcome_levels) + outcome_index
            parameter_rows.append(
                {
                    "parameter_index": index,
                    "parameter_id": f"b{index:0{width}d}",
                    "term": feature,
                    "selected_emotion_logit": outcome,
                    "reference_selected_emotion": model.reference_outcome,
                }
            )
    parameter_map = pd.DataFrame(parameter_rows)
    parameter_ids = parameter_map["parameter_id"].tolist()
    covariance = pd.DataFrame(model.covariance, columns=parameter_ids)
    covariance.insert(0, "parameter_id", parameter_ids)
    return parameter_map, covariance


def _multinomial_probabilities_and_gradients(
    model: MultinomialResult, design: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate all label probabilities and their coefficient gradients."""
    logits = design @ model.beta
    log_denominator = np.logaddexp.reduce(np.column_stack([logits, np.zeros(len(design))]), axis=1)
    nonreference = np.exp(logits - log_denominator[:, None])
    reference = np.exp(-log_denominator)[:, None]
    probabilities = np.column_stack([nonreference, reference])

    gradients = np.empty((len(design), len(probabilities[0]), model.beta.size))
    for row_index, (x_row, probability_row) in enumerate(zip(design, probabilities)):
        logit_jacobian = -probability_row[:, None] * probability_row[None, :-1]
        diagonal = np.arange(len(model.outcome_levels))
        logit_jacobian[diagonal, diagonal] += probability_row[:-1]
        gradients[row_index] = np.einsum("f,kl->kfl", x_row, logit_jacobian).reshape(
            len(probability_row), -1
        )
    return probabilities, gradients


def multinomial_absolute_probability_table(
    model: MultinomialResult,
    emotion_levels: Sequence[str],
) -> pd.DataFrame:
    """Return condition-specific absolute probabilities and one-SD changes.

    The focal trait is evaluated at z = -1, 0, and 1; all other traits are
    fixed at z = 0. Results are given for each intended emotion and for an
    equal-weight average over intended emotions.
    """
    emotion_levels = list(emotion_levels)
    selected_levels = [*model.outcome_levels, model.reference_outcome]
    trait_values = (-1.0, 0.0, 1.0)
    intended_rows = [*emotion_levels, "average_equal_weight"]
    result_rows: list[dict[str, object]] = []
    critical = stats.norm.ppf(0.975)

    for trait_name in TIPI_TRAITS:
        for condition_name in CONDITION_NAMES:
            design_rows = []
            for trait_value in trait_values:
                for intended_emotion in emotion_levels:
                    row = {
                        "intended_emotion": intended_emotion,
                        "condition": condition_name,
                        **{f"z_{name}": 0.0 for name in TIPI_TRAITS},
                    }
                    row[f"z_{trait_name}"] = trait_value
                    design_rows.append(row)
            frame = pd.DataFrame(design_rows)
            design, names, _ = _make_h4_design(frame, emotion_levels)
            if names != model.feature_names:
                raise ValueError("H4 prediction design does not match the fitted model")

            probabilities, gradients = _multinomial_probabilities_and_gradients(model, design)
            shape = (len(trait_values), len(emotion_levels), len(selected_levels))
            probabilities = probabilities.reshape(shape)
            gradients = gradients.reshape(*shape, model.beta.size)

            probabilities = np.concatenate(
                [probabilities, probabilities.mean(axis=1, keepdims=True)], axis=1
            )
            gradients = np.concatenate([gradients, gradients.mean(axis=1, keepdims=True)], axis=1)
            values = np.stack(
                [
                    probabilities[0],
                    probabilities[1],
                    probabilities[2],
                    probabilities[1] - probabilities[0],
                    probabilities[2] - probabilities[1],
                ]
            )
            value_gradients = np.stack(
                [
                    gradients[0],
                    gradients[1],
                    gradients[2],
                    gradients[1] - gradients[0],
                    gradients[2] - gradients[1],
                ]
            )

            flat_gradients = value_gradients.reshape(-1, model.beta.size)
            active = np.any(np.abs(flat_gradients) > 1e-14, axis=0)
            active_gradients = flat_gradients[:, active]
            active_covariance = model.covariance[np.ix_(active, active)]
            variances = np.einsum(
                "ij,jk,ik->i", active_gradients, active_covariance, active_gradients
            ).reshape(values.shape)
            standard_errors = np.sqrt(np.clip(variances, 0, np.inf))
            lower = values - critical * standard_errors
            upper = values + critical * standard_errors
            lower[:3] = np.clip(lower[:3], 0, 1)
            upper[:3] = np.clip(upper[:3], 0, 1)
            lower[3:] = np.clip(lower[3:], -1, 1)
            upper[3:] = np.clip(upper[3:], -1, 1)

            for intended_index, intended_emotion in enumerate(intended_rows):
                for selected_index, selected_emotion in enumerate(selected_levels):
                    result_rows.append(
                        {
                            "trait": trait_name,
                            "condition": condition_name,
                            "intended_emotion": intended_emotion,
                            "selected_emotion": selected_emotion,
                            "probability_z_minus_1": values[0, intended_index, selected_index],
                            "probability_z_minus_1_ci95_low": lower[
                                0, intended_index, selected_index
                            ],
                            "probability_z_minus_1_ci95_high": upper[
                                0, intended_index, selected_index
                            ],
                            "probability_z_0": values[1, intended_index, selected_index],
                            "probability_z_0_ci95_low": lower[1, intended_index, selected_index],
                            "probability_z_0_ci95_high": upper[1, intended_index, selected_index],
                            "probability_z_plus_1": values[2, intended_index, selected_index],
                            "probability_z_plus_1_ci95_low": lower[
                                2, intended_index, selected_index
                            ],
                            "probability_z_plus_1_ci95_high": upper[
                                2, intended_index, selected_index
                            ],
                            "change_z_minus_1_to_0": values[3, intended_index, selected_index],
                            "change_z_minus_1_to_0_ci95_low": lower[
                                3, intended_index, selected_index
                            ],
                            "change_z_minus_1_to_0_ci95_high": upper[
                                3, intended_index, selected_index
                            ],
                            "change_z_0_to_plus_1": values[4, intended_index, selected_index],
                            "change_z_0_to_plus_1_ci95_low": lower[
                                4, intended_index, selected_index
                            ],
                            "change_z_0_to_plus_1_ci95_high": upper[
                                4, intended_index, selected_index
                            ],
                            "other_traits": "fixed_at_z_0",
                        }
                    )
    return pd.DataFrame(result_rows)


def _wald_from_probability_contrasts(
    estimates: np.ndarray,
    gradients: np.ndarray,
    covariance: np.ndarray,
) -> tuple[float, int, float]:
    contrast_covariance = gradients @ covariance @ gradients.T
    contrast_covariance = (contrast_covariance + contrast_covariance.T) / 2
    degrees_freedom = int(np.linalg.matrix_rank(contrast_covariance, tol=1e-10))
    statistic = float(estimates @ np.linalg.pinv(contrast_covariance, rcond=1e-10) @ estimates)
    return statistic, degrees_freedom, float(stats.chi2.sf(statistic, degrees_freedom))


def _probability_contrast_row(
    estimate: float,
    gradient: np.ndarray,
    covariance: np.ndarray,
) -> dict[str, float]:
    standard_error = float(np.sqrt(np.clip(gradient @ covariance @ gradient, 0, np.inf)))
    z_value = estimate / standard_error
    critical = stats.norm.ppf(0.975)
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "ci95_low": max(-1.0, estimate - critical * standard_error),
        "ci95_high": min(1.0, estimate + critical * standard_error),
        "z": z_value,
        "p_value": float(2 * stats.norm.sf(abs(z_value))),
    }


def _average_intended_prediction_cache(
    model: MultinomialResult,
    emotion_levels: Sequence[str],
) -> dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]]:
    """Predict at z = -1, 0, 1, averaging equally over intended emotions."""
    emotion_levels = list(emotion_levels)
    cache = {}
    for trait_name in TIPI_TRAITS:
        for condition_name in CONDITION_NAMES:
            rows = []
            for trait_value in (-1, 0, 1):
                for intended_emotion in emotion_levels:
                    row = {
                        "intended_emotion": intended_emotion,
                        "condition": condition_name,
                        **{f"z_{name}": 0.0 for name in TIPI_TRAITS},
                    }
                    row[f"z_{trait_name}"] = trait_value
                    rows.append(row)
            design, names, _ = _make_h4_design(pd.DataFrame(rows), emotion_levels)
            if names != model.feature_names:
                raise ValueError("H4 follow-up design does not match the fitted model")
            probabilities, gradients = _multinomial_probabilities_and_gradients(model, design)
            shape = (3, len(emotion_levels), len(emotion_levels))
            probabilities = probabilities.reshape(shape).mean(axis=1)
            gradients = gradients.reshape(*shape, model.beta.size).mean(axis=1)
            for value_index, trait_value in enumerate((-1, 0, 1)):
                cache[(trait_name, condition_name, trait_value)] = (
                    probabilities[value_index],
                    gradients[value_index],
                )
    return cache


def multinomial_condition_effect_tables(
    model: MultinomialResult,
    emotion_levels: Sequence[str],
) -> dict[str, pd.DataFrame]:
    """Express H4 directly as condition effects at low, mean, and high traits."""
    cache = _average_intended_prediction_cache(model, emotion_levels)
    selected_levels = [*model.outcome_levels, model.reference_outcome]
    trait_values = (-1, 0, 1)
    condition_omnibus_rows = []
    distribution_rows = []
    label_rows = []
    moderation_distribution_rows = []
    moderation_label_rows = []

    for trait_name in TIPI_TRAITS:
        for trait_value in trait_values:
            if trait_value == 0 and trait_name != TIPI_TRAITS[0]:
                continue
            reported_trait = "all_traits_at_mean" if trait_value == 0 else trait_name
            scenario_probability, scenario_gradient = cache[(trait_name, "scenario", trait_value)]
            omnibus_estimates = []
            omnibus_gradients = []
            for condition_name in CONDITION_NAMES[1:]:
                probability, gradient = cache[(trait_name, condition_name, trait_value)]
                omnibus_estimates.append(probability - scenario_probability)
                omnibus_gradients.append(gradient - scenario_gradient)
            statistic, df, p_value = _wald_from_probability_contrasts(
                np.concatenate(omnibus_estimates),
                np.concatenate(omnibus_gradients),
                model.covariance,
            )
            condition_omnibus_rows.append(
                {
                    "trait": reported_trait,
                    "personality_z": trait_value,
                    "test": ("five_condition_emotion_distributions_equal_at_personality_value"),
                    "chi_square": statistic,
                    "df": df,
                    "p_value": p_value,
                    "intended_emotions": "equal_weight_average",
                    "other_traits": "fixed_at_z_0",
                }
            )

            for first_condition, second_condition in combinations(CONDITION_NAMES, 2):
                first_probability, first_gradient = cache[
                    (trait_name, first_condition, trait_value)
                ]
                second_probability, second_gradient = cache[
                    (trait_name, second_condition, trait_value)
                ]
                difference = first_probability - second_probability
                difference_gradient = first_gradient - second_gradient
                statistic, df, p_value = _wald_from_probability_contrasts(
                    difference,
                    difference_gradient,
                    model.covariance,
                )
                distribution_rows.append(
                    {
                        "trait": reported_trait,
                        "personality_z": trait_value,
                        "condition_1": first_condition,
                        "condition_2": second_condition,
                        "contrast": "condition_1_minus_condition_2",
                        "test": "complete_selected_emotion_distribution_difference",
                        "chi_square": statistic,
                        "df": df,
                        "p_value": p_value,
                        "intended_emotions": "equal_weight_average",
                        "other_traits": "fixed_at_z_0",
                    }
                )
                for selected_index, selected_emotion in enumerate(selected_levels):
                    test = _probability_contrast_row(
                        float(difference[selected_index]),
                        difference_gradient[selected_index],
                        model.covariance,
                    )
                    label_rows.append(
                        {
                            "trait": reported_trait,
                            "personality_z": trait_value,
                            "condition_1": first_condition,
                            "condition_2": second_condition,
                            "selected_emotion": selected_emotion,
                            "probability_condition_1": first_probability[selected_index],
                            "probability_condition_2": second_probability[selected_index],
                            "condition_probability_difference": test["estimate"],
                            "standard_error": test["standard_error"],
                            "ci95_low": test["ci95_low"],
                            "ci95_high": test["ci95_high"],
                            "z": test["z"],
                            "p_value": test["p_value"],
                            "intended_emotions": "equal_weight_average",
                            "other_traits": "fixed_at_z_0",
                        }
                    )

        for first_condition, second_condition in combinations(CONDITION_NAMES, 2):
            condition_differences = {}
            condition_gradients = {}
            for trait_value in trait_values:
                first_probability, first_gradient = cache[
                    (trait_name, first_condition, trait_value)
                ]
                second_probability, second_gradient = cache[
                    (trait_name, second_condition, trait_value)
                ]
                condition_differences[trait_value] = first_probability - second_probability
                condition_gradients[trait_value] = first_gradient - second_gradient

            moderation = condition_differences[1] - condition_differences[-1]
            moderation_gradient = condition_gradients[1] - condition_gradients[-1]
            statistic, df, p_value = _wald_from_probability_contrasts(
                moderation,
                moderation_gradient,
                model.covariance,
            )
            moderation_distribution_rows.append(
                {
                    "trait": trait_name,
                    "condition_1": first_condition,
                    "condition_2": second_condition,
                    "contrast": "condition_1_minus_condition_2",
                    "test": (
                        "change_in_complete_condition_distribution_contrast_"
                        "from_z_minus_1_to_plus_1"
                    ),
                    "chi_square": statistic,
                    "df": df,
                    "p_value": p_value,
                    "intended_emotions": "equal_weight_average",
                    "other_traits": "fixed_at_z_0",
                }
            )
            for selected_index, selected_emotion in enumerate(selected_levels):
                test = _probability_contrast_row(
                    float(moderation[selected_index]),
                    moderation_gradient[selected_index],
                    model.covariance,
                )
                moderation_label_rows.append(
                    {
                        "trait": trait_name,
                        "condition_1": first_condition,
                        "condition_2": second_condition,
                        "selected_emotion": selected_emotion,
                        "condition_difference_z_minus_1": condition_differences[-1][selected_index],
                        "condition_difference_z_0": condition_differences[0][selected_index],
                        "condition_difference_z_plus_1": condition_differences[1][selected_index],
                        "change_in_condition_difference_z_minus_1_to_plus_1": test["estimate"],
                        "change_per_one_sd_personality": test["estimate"] / 2,
                        "standard_error_z_minus_1_to_plus_1": test["standard_error"],
                        "ci95_low_z_minus_1_to_plus_1": test["ci95_low"],
                        "ci95_high_z_minus_1_to_plus_1": test["ci95_high"],
                        "z": test["z"],
                        "p_value": test["p_value"],
                        "intended_emotions": "equal_weight_average",
                        "other_traits": "fixed_at_z_0",
                    }
                )

    condition_omnibus = pd.DataFrame(condition_omnibus_rows)
    condition_omnibus["p_value_bh_all_11"] = _bh_adjust(condition_omnibus["p_value"])

    distribution_effects = pd.DataFrame(distribution_rows)
    distribution_effects["p_value_bh_within_trait_personality_10"] = distribution_effects.groupby(
        ["trait", "personality_z"]
    )["p_value"].transform(_bh_adjust)
    distribution_effects["p_value_bh_all_110"] = _bh_adjust(distribution_effects["p_value"])

    label_effects = pd.DataFrame(label_rows)
    label_effects["p_value_bh_within_trait_personality_120"] = label_effects.groupby(
        ["trait", "personality_z"]
    )["p_value"].transform(_bh_adjust)
    label_effects["p_value_bh_all_1320"] = _bh_adjust(label_effects["p_value"])

    moderation_distributions = pd.DataFrame(moderation_distribution_rows)
    moderation_distributions["p_value_bh_within_trait_10"] = moderation_distributions.groupby(
        "trait"
    )["p_value"].transform(_bh_adjust)
    moderation_distributions["p_value_bh_all_50"] = _bh_adjust(moderation_distributions["p_value"])

    moderation_labels = pd.DataFrame(moderation_label_rows)
    moderation_labels["p_value_bh_within_trait_120"] = moderation_labels.groupby("trait")[
        "p_value"
    ].transform(_bh_adjust)
    moderation_labels["p_value_bh_all_600"] = _bh_adjust(moderation_labels["p_value"])

    return {
        "h4_multinomial_condition_omnibus_by_personality.csv": condition_omnibus,
        "h4_multinomial_pairwise_condition_distributions_by_personality.csv": (
            distribution_effects
        ),
        "h4_multinomial_pairwise_condition_labels_by_personality.csv": label_effects,
        "h4_multinomial_pairwise_condition_moderation_distributions.csv": (
            moderation_distributions
        ),
        "h4_multinomial_pairwise_condition_moderation_labels.csv": moderation_labels,
    }


def multinomial_followup_tables(
    model: MultinomialResult,
    emotion_levels: Sequence[str],
) -> dict[str, pd.DataFrame]:
    """Build exploratory tests that locate and size H4 label moderation."""
    emotion_levels = list(emotion_levels)
    n_logits = len(model.outcome_levels)
    coefficient_standard_errors = np.sqrt(np.clip(np.diag(model.covariance), 0, np.inf))

    interaction_rows = []
    for feature_index, term in enumerate(model.feature_names):
        if ":z_" not in term:
            continue
        condition_name = term.split("[", 1)[1].split("]", 1)[0]
        trait_name = term.rsplit(":z_", 1)[1]
        for outcome_index, selected_emotion in enumerate(model.outcome_levels):
            parameter_index = feature_index * n_logits + outcome_index
            estimate = float(model.beta[feature_index, outcome_index])
            standard_error = float(coefficient_standard_errors[parameter_index])
            z_value = estimate / standard_error
            critical = stats.norm.ppf(0.975)
            interaction_rows.append(
                {
                    "trait": trait_name,
                    "condition_vs_scenario": condition_name,
                    "selected_emotion_logit": selected_emotion,
                    "reference_selected_emotion": model.reference_outcome,
                    "estimate_log_relative_odds": estimate,
                    "standard_error_two_way_cluster": standard_error,
                    "ci95_low_log_relative_odds": estimate - critical * standard_error,
                    "ci95_high_log_relative_odds": estimate + critical * standard_error,
                    "relative_odds_ratio": float(np.exp(estimate)),
                    "z": z_value,
                    "p_value": float(2 * stats.norm.sf(abs(z_value))),
                }
            )
    interaction_tests = pd.DataFrame(interaction_rows)
    interaction_tests["p_value_bh_within_trait"] = interaction_tests.groupby("trait")[
        "p_value"
    ].transform(_bh_adjust)
    interaction_tests["p_value_bh_all_220"] = _bh_adjust(interaction_tests["p_value"])

    cache = _average_intended_prediction_cache(model, emotion_levels)
    selected_levels = [*model.outcome_levels, model.reference_outcome]
    simple_rows = []
    selected_emotion_rows = []
    pair_distribution_rows = []
    pair_label_rows = []

    for trait_name in TIPI_TRAITS:
        for condition_name in CONDITION_NAMES:
            probability_minus, _ = cache[(trait_name, condition_name, -1)]
            probability_zero, gradient_zero = cache[(trait_name, condition_name, 0)]
            probability_plus, gradient_plus = cache[(trait_name, condition_name, 1)]
            change = probability_plus - probability_zero
            change_gradient = gradient_plus - gradient_zero
            for selected_index, selected_emotion in enumerate(selected_levels):
                test = _probability_contrast_row(
                    float(change[selected_index]),
                    change_gradient[selected_index],
                    model.covariance,
                )
                simple_rows.append(
                    {
                        "trait": trait_name,
                        "condition": condition_name,
                        "selected_emotion": selected_emotion,
                        "probability_z_minus_1": probability_minus[selected_index],
                        "probability_z_0": probability_zero[selected_index],
                        "probability_z_plus_1": probability_plus[selected_index],
                        "probability_change_z_0_to_plus_1": test["estimate"],
                        "standard_error": test["standard_error"],
                        "ci95_low": test["ci95_low"],
                        "ci95_high": test["ci95_high"],
                        "z": test["z"],
                        "p_value": test["p_value"],
                        "intended_emotions": "equal_weight_average",
                        "other_traits": "fixed_at_z_0",
                    }
                )

        scenario_zero, scenario_gradient_zero = cache[(trait_name, "scenario", 0)]
        scenario_plus, scenario_gradient_plus = cache[(trait_name, "scenario", 1)]
        scenario_change = scenario_plus - scenario_zero
        scenario_change_gradient = scenario_gradient_plus - scenario_gradient_zero
        for selected_index, selected_emotion in enumerate(selected_levels):
            estimates = []
            gradients = []
            for condition_name in CONDITION_NAMES[1:]:
                probability_zero, gradient_zero = cache[(trait_name, condition_name, 0)]
                probability_plus, gradient_plus = cache[(trait_name, condition_name, 1)]
                estimates.append(
                    probability_plus[selected_index]
                    - probability_zero[selected_index]
                    - scenario_change[selected_index]
                )
                gradients.append(
                    gradient_plus[selected_index]
                    - gradient_zero[selected_index]
                    - scenario_change_gradient[selected_index]
                )
            statistic, df, p_value = _wald_from_probability_contrasts(
                np.asarray(estimates), np.asarray(gradients), model.covariance
            )
            selected_emotion_rows.append(
                {
                    "trait": trait_name,
                    "selected_emotion": selected_emotion,
                    "test": "four_condition_differences_in_one_sd_probability_change_vs_scenario",
                    "chi_square": statistic,
                    "df": df,
                    "p_value": p_value,
                    "intended_emotions": "equal_weight_average",
                    "other_traits": "fixed_at_z_0",
                }
            )

        for first_condition, second_condition in combinations(CONDITION_NAMES, 2):
            first_zero, first_gradient_zero = cache[(trait_name, first_condition, 0)]
            first_plus, first_gradient_plus = cache[(trait_name, first_condition, 1)]
            second_zero, second_gradient_zero = cache[(trait_name, second_condition, 0)]
            second_plus, second_gradient_plus = cache[(trait_name, second_condition, 1)]
            estimates = (first_plus - first_zero) - (second_plus - second_zero)
            gradients = (first_gradient_plus - first_gradient_zero) - (
                second_gradient_plus - second_gradient_zero
            )
            statistic, df, p_value = _wald_from_probability_contrasts(
                estimates, gradients, model.covariance
            )
            pair_distribution_rows.append(
                {
                    "trait": trait_name,
                    "condition_1": first_condition,
                    "condition_2": second_condition,
                    "test": "difference_in_one_sd_probability_change_across_all_labels",
                    "chi_square": statistic,
                    "df": df,
                    "p_value": p_value,
                    "intended_emotions": "equal_weight_average",
                    "other_traits": "fixed_at_z_0",
                }
            )
            for selected_index, selected_emotion in enumerate(selected_levels):
                test = _probability_contrast_row(
                    float(estimates[selected_index]),
                    gradients[selected_index],
                    model.covariance,
                )
                pair_label_rows.append(
                    {
                        "trait": trait_name,
                        "condition_1": first_condition,
                        "condition_2": second_condition,
                        "selected_emotion": selected_emotion,
                        "difference_in_probability_change": test["estimate"],
                        "standard_error": test["standard_error"],
                        "ci95_low": test["ci95_low"],
                        "ci95_high": test["ci95_high"],
                        "z": test["z"],
                        "p_value": test["p_value"],
                        "intended_emotions": "equal_weight_average",
                        "other_traits": "fixed_at_z_0",
                    }
                )

    simple_effects = pd.DataFrame(simple_rows)
    simple_effects["p_value_bh_within_trait"] = simple_effects.groupby("trait")[
        "p_value"
    ].transform(_bh_adjust)
    simple_effects["p_value_bh_all_300"] = _bh_adjust(simple_effects["p_value"])

    selected_emotion_tests = pd.DataFrame(selected_emotion_rows)
    selected_emotion_tests["p_value_bh_within_trait"] = selected_emotion_tests.groupby("trait")[
        "p_value"
    ].transform(_bh_adjust)
    selected_emotion_tests["p_value_bh_all_60"] = _bh_adjust(selected_emotion_tests["p_value"])

    pair_distribution_tests = pd.DataFrame(pair_distribution_rows)
    pair_distribution_tests["p_value_bh_within_trait"] = pair_distribution_tests.groupby("trait")[
        "p_value"
    ].transform(_bh_adjust)
    pair_distribution_tests["p_value_bh_all_50"] = _bh_adjust(pair_distribution_tests["p_value"])

    pair_label_tests = pd.DataFrame(pair_label_rows)
    pair_label_tests["p_value_bh_within_trait_selected_emotion"] = pair_label_tests.groupby(
        ["trait", "selected_emotion"]
    )["p_value"].transform(_bh_adjust)
    pair_label_tests["p_value_bh_within_trait"] = pair_label_tests.groupby("trait")[
        "p_value"
    ].transform(_bh_adjust)
    pair_label_tests["p_value_bh_all_600"] = _bh_adjust(pair_label_tests["p_value"])

    combined_rows = []
    for moderation in selected_emotion_tests.itertuples(index=False):
        effects = simple_effects.loc[
            (simple_effects["trait"] == moderation.trait)
            & (simple_effects["selected_emotion"] == moderation.selected_emotion)
        ].set_index("condition")
        significant_global = effects.index[effects["p_value_bh_all_300"] < 0.05].tolist()
        significant_within_trait = effects.index[effects["p_value_bh_within_trait"] < 0.05].tolist()
        largest_condition = effects["probability_change_z_0_to_plus_1"].abs().idxmax()
        moderation_supported = moderation.p_value_bh_all_60 < 0.05
        if moderation_supported and significant_global:
            finding = "moderation_supported_with_globally_corrected_simple_effect"
        elif moderation_supported:
            finding = "moderation_supported_but_no_globally_corrected_simple_effect"
        elif significant_global:
            finding = "simple_effect_detected_without_selected_emotion_moderation"
        else:
            finding = "no_globally_corrected_selected_emotion_finding"
        row = {
            "trait": moderation.trait,
            "selected_emotion": moderation.selected_emotion,
            "moderation_chi_square": moderation.chi_square,
            "moderation_df": moderation.df,
            "moderation_p_value": moderation.p_value,
            "moderation_p_value_bh_within_trait": moderation.p_value_bh_within_trait,
            "moderation_p_value_bh_all_60": moderation.p_value_bh_all_60,
            "moderation_supported_bh_all_60": moderation_supported,
            "simple_effect_conditions_bh_within_trait": ";".join(significant_within_trait),
            "simple_effect_conditions_bh_all_300": ";".join(significant_global),
            "largest_absolute_simple_effect_condition": largest_condition,
            "largest_absolute_simple_effect_percentage_points": 100
            * effects.loc[largest_condition, "probability_change_z_0_to_plus_1"],
            "finding": finding,
            "intended_emotions": "equal_weight_average",
            "other_traits": "fixed_at_z_0",
        }
        for condition_name in CONDITION_NAMES:
            effect = effects.loc[condition_name]
            prefix = condition_name
            row.update(
                {
                    f"{prefix}_probability_z_0": effect["probability_z_0"],
                    f"{prefix}_probability_z_plus_1": effect["probability_z_plus_1"],
                    f"{prefix}_change_percentage_points": 100
                    * effect["probability_change_z_0_to_plus_1"],
                    f"{prefix}_change_ci95_low_percentage_points": 100 * effect["ci95_low"],
                    f"{prefix}_change_ci95_high_percentage_points": 100 * effect["ci95_high"],
                    f"{prefix}_simple_p_value": effect["p_value"],
                    f"{prefix}_simple_p_value_bh_within_trait": effect["p_value_bh_within_trait"],
                    f"{prefix}_simple_p_value_bh_all_300": effect["p_value_bh_all_300"],
                }
            )
        combined_rows.append(row)
    combined_findings = pd.DataFrame(combined_rows)

    effect_size_rows = []
    for trait_name in TIPI_TRAITS:
        within_values = simple_effects.loc[
            simple_effects["trait"] == trait_name, "probability_change_z_0_to_plus_1"
        ].abs()
        moderation_values = pair_label_tests.loc[
            pair_label_tests["trait"] == trait_name, "difference_in_probability_change"
        ].abs()
        for metric, values in (
            ("within_condition_one_sd_personality_probability_change", within_values),
            ("pairwise_condition_difference_in_probability_change", moderation_values),
        ):
            effect_size_rows.append(
                {
                    "trait": trait_name,
                    "metric": metric,
                    "estimates": len(values),
                    "mean_absolute_percentage_points": 100 * values.mean(),
                    "median_absolute_percentage_points": 100 * values.median(),
                    "maximum_absolute_percentage_points": 100 * values.max(),
                    "proportion_at_least_1_percentage_point": (values >= 0.01).mean(),
                    "proportion_at_least_2_percentage_points": (values >= 0.02).mean(),
                    "proportion_at_least_5_percentage_points": (values >= 0.05).mean(),
                }
            )
    effect_sizes = pd.DataFrame(effect_size_rows)

    return {
        "h4_multinomial_interaction_coefficients_followup.csv": interaction_tests,
        "h4_multinomial_probability_simple_effects.csv": simple_effects,
        "h4_multinomial_selected_emotion_moderation.csv": selected_emotion_tests,
        "h4_multinomial_selected_emotion_findings.csv": combined_findings,
        "h4_multinomial_pairwise_condition_distributions.csv": pair_distribution_tests,
        "h4_multinomial_pairwise_condition_selected_emotions.csv": pair_label_tests,
        "h4_multinomial_probability_effect_sizes.csv": effect_sizes,
    }
