"""Shared statistical models and utilities for protocol hypothesis analyses."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import linalg, optimize, special, stats

from analysis.protocol_data import (
    CONDITION_NAMES,
    FACTORIAL_CONDITIONS,
    LoadedData,
)

ALPHA = 0.05
EPS = np.finfo(float).eps


def _bh_adjust(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    adjusted = np.full(values.shape, np.nan)
    finite = np.isfinite(values)
    if not finite.any():
        return adjusted
    selected = values[finite]
    order = np.argsort(selected)
    ranked = selected[order]
    m = len(ranked)
    corrected = ranked * m / np.arange(1, m + 1)
    corrected = np.minimum.accumulate(corrected[::-1])[::-1]
    corrected = np.clip(corrected, 0, 1)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(m)
    adjusted[finite] = corrected[inverse]
    return adjusted


def _format_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "< .001"
    return f"= {value:.3f}".replace("0.", ".")


def _normal_ci(estimate: float, standard_error: float) -> tuple[float, float]:
    critical = stats.norm.ppf(1 - ALPHA / 2)
    return estimate - critical * standard_error, estimate + critical * standard_error


def _marginal_logistic_probability(linear_predictor: float, variance: float) -> float:
    """Integrate a logistic mean over a zero-mean normal random effect."""
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    values = special.expit(linear_predictor + np.sqrt(2 * variance) * nodes)
    return float(np.dot(weights, values) / np.sqrt(np.pi))


def _mean_t_ci(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 2:
        return float("nan"), float("nan")
    sem = stats.sem(array)
    critical = stats.t.ppf(1 - ALPHA / 2, len(array) - 1)
    mean = float(array.mean())
    return mean - critical * sem, mean + critical * sem


def _macro_f1(intended: Sequence[str], selected: Sequence[str], labels: Sequence[str]) -> float:
    true = np.asarray(intended, dtype=object)
    predicted = np.asarray(selected, dtype=object)
    f_scores: list[float] = []
    for label in labels:
        tp = int(np.sum((true == label) & (predicted == label)))
        fp = int(np.sum((true != label) & (predicted == label)))
        fn = int(np.sum((true == label) & (predicted != label)))
        denominator = 2 * tp + fp + fn
        f_scores.append(0.0 if denominator == 0 else 2 * tp / denominator)
    return float(np.mean(f_scores))


def _factor_dummies(
    values: Sequence[str], levels: Sequence[str], prefix: str
) -> tuple[np.ndarray, list[str]]:
    """
    Convert a sequence of strings to a sequence of dummy variables. Each level is converted to a dummy variable, except for the first level, which is omitted.
    """
    array = np.asarray(values, dtype=object)
    columns = [(array == level).astype(float) for level in levels[1:]]
    names = [f"{prefix}[{level}]" for level in levels[1:]]
    return np.column_stack(columns), names


def _factor_codes(values: Sequence[object]) -> tuple[np.ndarray, list[str]]:
    strings = pd.Series(values, dtype="string")
    levels = sorted(strings.dropna().astype(str).unique().tolist())
    lookup = {value: index for index, value in enumerate(levels)}
    codes = strings.astype(str).map(lookup).to_numpy(dtype=int)
    return codes, levels


@dataclass
class GLMMResult:
    family: str
    beta: np.ndarray
    covariance: np.ndarray
    names: list[str]
    participant_levels: list[str]
    participant_effects: np.ndarray
    item_levels: list[str]
    item_effects: np.ndarray
    participant_variance: float
    item_variance: float
    dispersion: float | None
    log_likelihood: float
    converged: bool
    outer_message: str
    mode_iterations: int
    n_observations: int
    n_participants: int
    n_items: int

    def participant_effect_table(self) -> pd.DataFrame:
        """Return participant conditional modes with their original IDs."""
        return pd.DataFrame(
            {
                "participant_id": self.participant_levels,
                "random_intercept": self.participant_effects,
            }
        )

    def item_effect_table(self) -> pd.DataFrame:
        """Return item conditional modes with their original IDs."""
        return pd.DataFrame(
            {
                "item_id": self.item_levels,
                "random_intercept": self.item_effects,
            }
        )

    def coefficient_table(self) -> pd.DataFrame:
        standard_errors = np.sqrt(np.clip(np.diag(self.covariance), 0, np.inf))
        z_values = self.beta / standard_errors
        p_values = 2 * stats.norm.sf(np.abs(z_values))  # two-sided p-values
        lower = self.beta - stats.norm.ppf(0.975) * standard_errors
        upper = self.beta + stats.norm.ppf(0.975) * standard_errors
        table = pd.DataFrame(
            {
                "term": self.names,
                "estimate_log_scale": self.beta,  # log-odds scale
                "standard_error": standard_errors,
                "z": z_values,
                "p_value": p_values,
                "ci95_low_log_scale": lower,
                "ci95_high_log_scale": upper,
            }
        )
        if self.family in {"binomial", "poisson", "negative_binomial"}:
            table["ratio"] = np.exp(self.beta)
            table["ratio_ci95_low"] = np.exp(lower)
            table["ratio_ci95_high"] = np.exp(upper)
        return table


def _family_quantities(
    family: str, y: np.ndarray, eta: np.ndarray, dispersion: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if family == "binomial":
        mu = special.expit(np.clip(eta, -35, 35))
        score = y - mu
        weight = np.clip(mu * (1 - mu), 1e-8, np.inf)
        log_likelihood = float(np.sum(y * eta - np.logaddexp(0, eta)))
    elif family == "poisson":
        mu = np.exp(np.clip(eta, -20, 20))
        score = y - mu
        weight = np.clip(mu, 1e-8, np.inf)
        log_likelihood = float(np.sum(y * eta - mu - special.gammaln(y + 1)))
    elif family == "negative_binomial":
        if dispersion is None or dispersion <= 0:
            raise ValueError("Negative-binomial dispersion must be positive")
        mu = np.exp(np.clip(eta, -20, 20))
        size = 1.0 / dispersion
        score = size * (y - mu) / (size + mu)
        weight = size * mu * (size + y) / np.square(size + mu)
        weight = np.clip(weight, 1e-8, np.inf)
        log_likelihood = float(
            np.sum(
                special.gammaln(y + size)
                - special.gammaln(size)
                - special.gammaln(y + 1)
                + size * (np.log(size) - np.log(size + mu))
                + y * (np.log(np.clip(mu, EPS, np.inf)) - np.log(size + mu))
            )
        )
    else:
        raise ValueError(f"Unsupported GLMM family {family!r}")
    return mu, score, weight, log_likelihood


def _glmm_hessian(
    x: np.ndarray,
    weight: np.ndarray,
    participant: np.ndarray,
    item: np.ndarray,
    n_participants: int,
    n_items: int,
    participant_variance: float,
    item_variance: float,
) -> np.ndarray:
    n_fixed = x.shape[1]
    size = n_fixed + n_participants + n_items
    hessian = np.zeros((size, size), dtype=float)
    hessian[:n_fixed, :n_fixed] = x.T @ (weight[:, None] * x)

    participant_x = np.zeros((n_participants, n_fixed), dtype=float)
    item_x = np.zeros((n_items, n_fixed), dtype=float)
    np.add.at(participant_x, participant, weight[:, None] * x)
    np.add.at(item_x, item, weight[:, None] * x)
    participant_slice = slice(n_fixed, n_fixed + n_participants)
    item_slice = slice(n_fixed + n_participants, size)
    hessian[:n_fixed, participant_slice] = participant_x.T
    hessian[participant_slice, :n_fixed] = participant_x
    hessian[:n_fixed, item_slice] = item_x.T
    hessian[item_slice, :n_fixed] = item_x

    participant_diagonal = (
        np.bincount(participant, weights=weight, minlength=n_participants)
        + 1.0 / participant_variance
    )
    item_diagonal = np.bincount(item, weights=weight, minlength=n_items) + 1.0 / item_variance
    hessian[participant_slice, participant_slice] = np.diag(participant_diagonal)
    hessian[item_slice, item_slice] = np.diag(item_diagonal)
    cross = np.zeros((n_participants, n_items), dtype=float)
    np.add.at(cross, (participant, item), weight)
    hessian[participant_slice, item_slice] = cross
    hessian[item_slice, participant_slice] = cross.T
    return hessian


def _fit_glmm_mode(
    y: np.ndarray,
    x: np.ndarray,
    participant: np.ndarray,
    item: np.ndarray,
    family: str,
    participant_variance: float,
    item_variance: float,
    dispersion: float | None,
    initial_beta: np.ndarray,
    max_iterations: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, bool]:
    n_participants = int(participant.max()) + 1
    n_items = int(item.max()) + 1
    beta = initial_beta.copy()
    participant_effect = np.zeros(n_participants, dtype=float)
    item_effect = np.zeros(n_items, dtype=float)

    def penalized_value(
        fixed: np.ndarray, participant_re: np.ndarray, item_re: np.ndarray
    ) -> float:
        eta = x @ fixed + participant_re[participant] + item_re[item]
        *_, conditional = _family_quantities(family, y, eta, dispersion)
        return (
            conditional
            - 0.5 * np.dot(participant_re, participant_re) / participant_variance
            - 0.5 * np.dot(item_re, item_re) / item_variance
        )

    current_value = penalized_value(beta, participant_effect, item_effect)
    converged = False
    hessian = np.empty((0, 0))
    conditional = float("nan")
    for iteration in range(1, max_iterations + 1):
        eta = x @ beta + participant_effect[participant] + item_effect[item]
        _, score, weight, conditional = _family_quantities(family, y, eta, dispersion)
        hessian = _glmm_hessian(
            x,
            weight,
            participant,
            item,
            n_participants,
            n_items,
            participant_variance,
            item_variance,
        )
        gradient = np.concatenate(
            [
                x.T @ score,
                np.bincount(participant, weights=score, minlength=n_participants)
                - participant_effect / participant_variance,
                np.bincount(item, weights=score, minlength=n_items) - item_effect / item_variance,
            ]
        )
        try:
            step = linalg.solve(hessian, gradient, assume_a="pos", check_finite=False)
        except linalg.LinAlgError:
            step = linalg.solve(
                hessian + np.eye(len(hessian)) * 1e-7,
                gradient,
                assume_a="sym",
                check_finite=False,
            )
        n_fixed = x.shape[1]
        scale = 1.0
        accepted = False
        for _ in range(15):
            candidate_beta = beta + scale * step[:n_fixed]
            candidate_participant = (
                participant_effect + scale * step[n_fixed : n_fixed + n_participants]
            )
            candidate_item = item_effect + scale * step[n_fixed + n_participants :]
            candidate_value = penalized_value(candidate_beta, candidate_participant, candidate_item)
            if np.isfinite(candidate_value) and candidate_value >= current_value - 1e-8:
                beta = candidate_beta
                participant_effect = candidate_participant
                item_effect = candidate_item
                current_value = candidate_value
                accepted = True
                break
            scale *= 0.5
        maximum_step = float(np.max(np.abs(scale * step))) if accepted else float("inf")
        maximum_gradient = float(np.max(np.abs(gradient)))
        if accepted and maximum_step < 2e-7 and maximum_gradient < 2e-4:
            converged = True
            break
        if not accepted:
            break

    eta = x @ beta + participant_effect[participant] + item_effect[item]
    _, _, weight, conditional = _family_quantities(family, y, eta, dispersion)
    hessian = _glmm_hessian(
        x,
        weight,
        participant,
        item,
        n_participants,
        n_items,
        participant_variance,
        item_variance,
    )
    return (
        beta,
        participant_effect,
        item_effect,
        hessian,
        conditional,
        iteration,
        converged,
    )


def fit_crossed_glmm(
    y: Sequence[float],
    x: np.ndarray,
    names: Sequence[str],
    participant_values: Sequence[object],
    item_values: Sequence[object],
    family: str = "binomial",
) -> GLMMResult:
    y_array = np.asarray(y, dtype=float)
    x_array = np.asarray(x, dtype=float)
    participant, participant_levels = _factor_codes(participant_values)
    item, item_levels = _factor_codes(item_values)
    n_participants = len(participant_levels)
    n_items = len(item_levels)

    if family == "binomial":
        mean = float(np.clip(y_array.mean(), 1e-4, 1 - 1e-4))
        initial_intercept = special.logit(mean)
    else:
        initial_intercept = math.log(max(float(y_array.mean()), 1e-3))
    initial_beta = np.zeros(x_array.shape[1], dtype=float)
    initial_beta[0] = initial_intercept
    initial_theta = [math.log(0.5), math.log(0.5)]
    bounds = [(-8.0, 4.0), (-8.0, 4.0)]
    if family == "negative_binomial":
        variance = float(np.var(y_array, ddof=1))
        mean = max(float(np.mean(y_array)), 1e-6)
        alpha_start = max((variance - mean) / (mean * mean), 0.1)
        initial_theta.append(math.log(alpha_start))
        bounds.append((-8.0, 5.0))

    evaluation_cache: dict[tuple[float, ...], tuple[float, tuple[object, ...]]] = {}

    def evaluate(theta: np.ndarray) -> tuple[float, tuple[object, ...]]:
        key = tuple(np.round(theta, 10))
        if key in evaluation_cache:
            return evaluation_cache[key]
        participant_variance = float(np.exp(theta[0]))
        item_variance = float(np.exp(theta[1]))
        dispersion = float(np.exp(theta[2])) if len(theta) == 3 else None
        mode = _fit_glmm_mode(
            y_array,
            x_array,
            participant,
            item,
            family,
            participant_variance,
            item_variance,
            dispersion,
            initial_beta,
        )
        _beta, participant_effect, item_effect, hessian, conditional, *_ = mode
        random_hessian = hessian[x_array.shape[1] :, x_array.shape[1] :]
        sign, log_determinant = np.linalg.slogdet(random_hessian)
        if sign <= 0 or not np.isfinite(log_determinant):
            value = 1e100
        else:
            log_likelihood = (
                conditional
                - 0.5 * np.dot(participant_effect, participant_effect) / participant_variance
                - 0.5 * np.dot(item_effect, item_effect) / item_variance
                - 0.5 * n_participants * math.log(participant_variance)
                - 0.5 * n_items * math.log(item_variance)
                - 0.5 * log_determinant
            )
            value = -float(log_likelihood)
        result = (value, mode)
        evaluation_cache[key] = result
        return result

    outer = optimize.minimize(
        lambda theta: evaluate(theta)[0],
        np.asarray(initial_theta),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 60, "ftol": 1e-8, "gtol": 2e-5, "maxls": 25},
    )
    theta = outer.x
    negative_log_likelihood, mode = evaluate(theta)
    beta, participant_effects, item_effects, hessian, _, iterations, mode_converged = mode
    n_fixed = x_array.shape[1]
    try:
        inverse_columns = linalg.solve(
            hessian,
            np.eye(len(hessian), n_fixed),
            assume_a="pos",
            check_finite=False,
        )
        covariance = inverse_columns[:n_fixed, :]
    except linalg.LinAlgError:
        covariance = np.linalg.pinv(hessian)[:n_fixed, :n_fixed]
    covariance = (covariance + covariance.T) / 2
    return GLMMResult(
        family=family,
        beta=beta,
        covariance=covariance,
        names=list(names),
        participant_levels=participant_levels,
        participant_effects=participant_effects,
        item_levels=item_levels,
        item_effects=item_effects,
        participant_variance=float(np.exp(theta[0])),
        item_variance=float(np.exp(theta[1])),
        dispersion=float(np.exp(theta[2])) if len(theta) == 3 else None,
        log_likelihood=-negative_log_likelihood,
        converged=bool(outer.success and mode_converged),
        outer_message=str(outer.message),
        mode_iterations=iterations,
        n_observations=len(y_array),
        n_participants=n_participants,
        n_items=n_items,
    )


@dataclass
class LMMResult:
    beta: np.ndarray
    covariance: np.ndarray
    names: list[str]
    participant_variance: float
    item_variance: float
    residual_variance: float
    log_likelihood: float
    reml: bool
    converged: bool
    message: str
    n_observations: int
    n_participants: int
    n_items: int

    def coefficient_table(self) -> pd.DataFrame:
        standard_errors = np.sqrt(np.clip(np.diag(self.covariance), 0, np.inf))
        z_values = self.beta / standard_errors
        p_values = 2 * stats.norm.sf(np.abs(z_values))
        lower = self.beta - stats.norm.ppf(0.975) * standard_errors
        upper = self.beta + stats.norm.ppf(0.975) * standard_errors
        return pd.DataFrame(
            {
                "term": self.names,
                "estimate": self.beta,
                "standard_error": standard_errors,
                "z": z_values,
                "p_value": p_values,
                "ci95_low": lower,
                "ci95_high": upper,
            }
        )


def fit_crossed_lmm(
    y: Sequence[float],
    x: np.ndarray,
    names: Sequence[str],
    participant_values: Sequence[object],
    item_values: Sequence[object],
    reml: bool = True,
) -> LMMResult:
    y_array = np.asarray(y, dtype=float)
    x_array = np.asarray(x, dtype=float)
    participant, participant_levels = _factor_codes(participant_values)
    item, item_levels = _factor_codes(item_values)
    n = len(y_array)
    n_fixed = x_array.shape[1]
    n_participants = len(participant_levels)
    n_items = len(item_levels)
    n_random = n_participants + n_items
    if n != x_array.shape[0] or n_fixed != len(names):
        raise ValueError("LMM design dimensions do not match")
    if not np.isfinite(y_array).all() or not np.isfinite(x_array).all():
        raise ValueError("LMM input contains non-finite values")

    ztz = np.zeros((n_random, n_random), dtype=float)
    participant_count = np.bincount(participant, minlength=n_participants)
    item_count = np.bincount(item, minlength=n_items)
    ztz[np.arange(n_participants), np.arange(n_participants)] = participant_count
    item_indices = n_participants + np.arange(n_items)
    ztz[item_indices, item_indices] = item_count
    cross = np.zeros((n_participants, n_items), dtype=float)
    np.add.at(cross, (participant, item), 1.0)
    ztz[:n_participants, n_participants:] = cross
    ztz[n_participants:, :n_participants] = cross.T

    def z_transpose(values: np.ndarray) -> np.ndarray:
        matrix = values[:, None] if values.ndim == 1 else values
        result = np.zeros((n_random, matrix.shape[1]), dtype=float)
        np.add.at(result[:n_participants], participant, matrix)
        np.add.at(result[n_participants:], item, matrix)
        return result

    def z_multiply(values: np.ndarray) -> np.ndarray:
        return values[participant] + values[n_participants + item]

    total_variance = max(float(np.var(y_array, ddof=1)), 1e-4)
    initial = np.log([0.2 * total_variance, 0.2 * total_variance, 0.6 * total_variance])
    bounds = [(-12.0, 8.0), (-12.0, 8.0), (-12.0, 8.0)]
    cache: dict[tuple[float, ...], tuple[float, tuple[object, ...]]] = {}

    def evaluate(theta: np.ndarray) -> tuple[float, tuple[object, ...]]:
        key = tuple(np.round(theta, 11))
        if key in cache:
            return cache[key]
        participant_variance, item_variance, residual_variance = np.exp(theta)
        inverse_random = np.concatenate(
            [
                np.full(n_participants, 1.0 / participant_variance),
                np.full(n_items, 1.0 / item_variance),
            ]
        )
        mixed = ztz / residual_variance + np.diag(inverse_random)
        try:
            factor = linalg.cho_factor(mixed, lower=True, check_finite=False)
        except linalg.LinAlgError:
            result = (1e100, ())
            cache[key] = result
            return result

        def apply_v_inverse(values: np.ndarray) -> np.ndarray:
            matrix = values[:, None] if values.ndim == 1 else values
            zt_values = z_transpose(matrix)
            correction = linalg.cho_solve(factor, zt_values, check_finite=False)
            answer = matrix / residual_variance - z_multiply(correction) / (
                residual_variance * residual_variance
            )
            return answer[:, 0] if values.ndim == 1 else answer

        vinv_x = apply_v_inverse(x_array)
        xt_vinv_x = x_array.T @ vinv_x
        try:
            beta = linalg.solve(
                xt_vinv_x,
                x_array.T @ apply_v_inverse(y_array),
                assume_a="pos",
                check_finite=False,
            )
            covariance = linalg.inv(xt_vinv_x, check_finite=False)
        except linalg.LinAlgError:
            result = (1e100, ())
            cache[key] = result
            return result
        residual = y_array - x_array @ beta
        quadratic = float(residual @ apply_v_inverse(residual))
        logdet_mixed = 2 * np.log(np.diag(factor[0])).sum()
        logdet_v = (
            n * math.log(residual_variance)
            + n_participants * math.log(participant_variance)
            + n_items * math.log(item_variance)
            + logdet_mixed
        )
        if reml:
            sign, logdet_fixed = np.linalg.slogdet(xt_vinv_x)
            if sign <= 0:
                value = 1e100
            else:
                log_likelihood = -0.5 * (
                    (n - n_fixed) * math.log(2 * math.pi) + logdet_v + logdet_fixed + quadratic
                )
                value = -log_likelihood
        else:
            log_likelihood = -0.5 * (n * math.log(2 * math.pi) + logdet_v + quadratic)
            value = -log_likelihood
        details = (beta, covariance)
        result = (float(value), details)
        cache[key] = result
        return result

    outer = optimize.minimize(
        lambda theta: evaluate(theta)[0],
        initial,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 80, "ftol": 1e-10, "gtol": 1e-6},
    )
    value, details = evaluate(outer.x)
    if not details:
        raise RuntimeError(f"LMM failed: {outer.message}")
    beta, covariance = details
    participant_variance, item_variance, residual_variance = np.exp(outer.x)
    return LMMResult(
        beta=beta,
        covariance=(covariance + covariance.T) / 2,
        names=list(names),
        participant_variance=float(participant_variance),
        item_variance=float(item_variance),
        residual_variance=float(residual_variance),
        log_likelihood=-value,
        reml=reml,
        converged=bool(outer.success),
        message=str(outer.message),
        n_observations=n,
        n_participants=n_participants,
        n_items=n_items,
    )


@dataclass
class MultinomialResult:
    beta: np.ndarray
    covariance: np.ndarray
    feature_names: list[str]
    outcome_levels: list[str]
    reference_outcome: str
    log_likelihood: float
    converged: bool
    message: str
    n_observations: int


def fit_clustered_multinomial(
    frame: pd.DataFrame,
    x: np.ndarray,
    feature_names: Sequence[str],
    outcome_column: str,
    outcome_levels: Sequence[str],
) -> MultinomialResult:
    """Fit multinomial MLE with two-way participant/item clustered inference.

    The protocol does not define a multinomial random-effect covariance
    structure, and common Python mixed-model libraries do not implement a
    crossed 12-category GLMM.  This marginal multinomial model retains the
    specified fixed effects and uses participant/item multiway cluster-robust
    covariance, the frequentist population-average analogue used here for H4.
    """

    levels = list(outcome_levels)
    reference = levels[-1]
    nonreference = levels[:-1]
    n_classes = len(levels)
    n_logits = n_classes - 1
    outcome_lookup = {value: index for index, value in enumerate(levels)}
    outcome = frame[outcome_column].map(outcome_lookup).to_numpy(dtype=int)
    if np.any(outcome < 0):
        raise ValueError("Unknown multinomial outcome label")
    x_array = np.asarray(x, dtype=float)
    n_features = x_array.shape[1]

    grouping = pd.DataFrame(
        {
            "participant_id": frame["participant_id"].to_numpy(),
            "intended_emotion": frame["intended_emotion"].to_numpy(),
        }
    )
    group_codes, group_rows = pd.factorize(pd.MultiIndex.from_frame(grouping), sort=True)
    n_groups = len(group_rows)
    group_x = np.zeros((n_groups, n_features), dtype=float)
    first_indices = np.full(n_groups, -1, dtype=int)
    for index, code in enumerate(group_codes):
        if first_indices[code] < 0:
            first_indices[code] = index
    group_x[:] = x_array[first_indices]
    counts = np.zeros((n_groups, n_classes), dtype=float)
    np.add.at(counts, (group_codes, outcome), 1.0)
    totals = counts.sum(axis=1)

    def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        beta = parameters.reshape(n_features, n_logits)
        eta = group_x @ beta
        log_denominator = special.logsumexp(np.column_stack([eta, np.zeros(n_groups)]), axis=1)
        log_likelihood = float(
            np.sum(counts[:, :n_logits] * eta) - np.sum(totals * log_denominator)
        )
        probabilities = np.exp(eta - log_denominator[:, None])
        gradient = group_x.T @ (counts[:, :n_logits] - totals[:, None] * probabilities)
        return -log_likelihood, -gradient.ravel()

    outer = optimize.minimize(
        objective,
        np.zeros(n_features * n_logits),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 600, "ftol": 1e-11, "gtol": 1e-6, "maxls": 40},
    )
    beta = outer.x.reshape(n_features, n_logits)
    eta_group = group_x @ beta
    logden_group = special.logsumexp(np.column_stack([eta_group, np.zeros(n_groups)]), axis=1)
    probabilities_group = np.exp(eta_group - logden_group[:, None])

    dimension = n_features * n_logits
    hessian = np.zeros((dimension, dimension), dtype=float)
    for first_class in range(n_logits):
        first_indices_block = np.arange(n_features) * n_logits + first_class
        for second_class in range(n_logits):
            second_indices_block = np.arange(n_features) * n_logits + second_class
            weight = (
                totals
                * probabilities_group[:, first_class]
                * (
                    (1.0 if first_class == second_class else 0.0)
                    - probabilities_group[:, second_class]
                )
            )
            block = group_x.T @ (weight[:, None] * group_x)
            hessian[np.ix_(first_indices_block, second_indices_block)] = block
    hessian = (hessian + hessian.T) / 2
    bread = np.linalg.pinv(hessian, rcond=1e-11)

    eta = x_array @ beta
    logden = special.logsumexp(np.column_stack([eta, np.zeros(len(frame))]), axis=1)
    probabilities = np.exp(eta - logden[:, None])
    residual = -probabilities
    observed_nonreference = outcome < n_logits
    residual[np.flatnonzero(observed_nonreference), outcome[observed_nonreference]] += 1.0
    row_scores = (x_array[:, :, None] * residual[:, None, :]).reshape(len(frame), dimension)
    participant_codes, participant_levels = pd.factorize(frame["participant_id"], sort=True)
    item_codes, item_levels = pd.factorize(frame["item_id"], sort=True)
    participant_scores = np.zeros((len(participant_levels), dimension), dtype=float)
    item_scores = np.zeros((len(item_levels), dimension), dtype=float)
    np.add.at(participant_scores, participant_codes, row_scores)
    np.add.at(item_scores, item_codes, row_scores)
    observation_meat = row_scores.T @ row_scores
    finite_sample_base = (len(frame) - 1) / (len(frame) - dimension)
    correction_participant = (
        len(participant_levels) / (len(participant_levels) - 1) * finite_sample_base
    )
    correction_item = len(item_levels) / (len(item_levels) - 1) * finite_sample_base
    correction_observation = len(frame) / (len(frame) - 1) * finite_sample_base
    meat = (
        correction_participant * (participant_scores.T @ participant_scores)
        + correction_item * (item_scores.T @ item_scores)
        - correction_observation * observation_meat
    )
    covariance = bread @ meat @ bread
    covariance = (covariance + covariance.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # Multiway inclusion-exclusion covariance can have small negative
    # eigenvalues in finite samples.  The standard positive-semidefinite CGM
    # adjustment truncates those directions to zero.
    covariance = (eigenvectors * np.maximum(eigenvalues, 0.0)) @ eigenvectors.T
    return MultinomialResult(
        beta=beta,
        covariance=covariance,
        feature_names=list(feature_names),
        outcome_levels=nonreference,
        reference_outcome=reference,
        log_likelihood=-float(outer.fun),
        converged=bool(outer.success),
        message=str(outer.message),
        n_observations=len(frame),
    )


def _wald_test(
    beta: np.ndarray, covariance: np.ndarray, indices: Sequence[int]
) -> tuple[float, int, float]:
    index = np.asarray(indices, dtype=int)
    estimates = beta[index]
    sub_covariance = covariance[np.ix_(index, index)]
    rank = int(np.linalg.matrix_rank(sub_covariance, tol=1e-9))
    statistic = float(estimates @ np.linalg.pinv(sub_covariance, rcond=1e-9) @ estimates)
    return statistic, rank, float(stats.chi2.sf(statistic, rank))


def _lrt(full: GLMMResult, reduced: GLMMResult, degrees_freedom: int) -> tuple[float, float]:
    statistic = max(0.0, 2 * (full.log_likelihood - reduced.log_likelihood))
    return statistic, float(stats.chi2.sf(statistic, degrees_freedom))


@dataclass
class FactorialAccuracyResult:
    """One shared H1-H3 model and its model-level derived quantities."""

    model: GLMMResult
    coefficients: pd.DataFrame
    predictions: pd.DataFrame
    probability_contrasts: pd.DataFrame


def fit_factorial_accuracy(data: LoadedData) -> FactorialAccuracyResult:
    """Fit the common 2 x 2 crossed-logistic model used by H1-H3."""
    frame = data.label_trials.loc[data.label_trials["condition"].isin(FACTORIAL_CONDITIONS)].copy()
    frame["context_effect"] = frame["condition"].map(
        lambda value: -0.5 if FACTORIAL_CONDITIONS[value][0] == 0 else 0.5
    )
    frame["visual_effect"] = frame["condition"].map(
        lambda value: -0.5 if FACTORIAL_CONDITIONS[value][1] == 0 else 0.5
    )
    frame["context_x_visual"] = frame["context_effect"] * frame["visual_effect"]
    names = [
        "intercept",
        "context",
        "visualized_motion",
        "context_x_visualized_motion",
    ]
    design = np.column_stack(
        [
            np.ones(len(frame)),
            frame["context_effect"],
            frame["visual_effect"],
            frame["context_x_visual"],
        ]
    )
    model = fit_crossed_glmm(
        frame["correct"],
        design,
        names,
        frame["participant_id"],
        frame["item_id"],
        family="binomial",
    )
    coefficients = model.coefficient_table()

    prediction_rows: list[dict[str, object]] = []
    condition_vectors: dict[str, np.ndarray] = {}
    total_random_variance = model.participant_variance + model.item_variance
    for condition, (context, visual) in FACTORIAL_CONDITIONS.items():
        context_effect = context - 0.5
        visual_effect = visual - 0.5
        vector = np.asarray([1.0, context_effect, visual_effect, context_effect * visual_effect])
        condition_vectors[condition] = vector
        eta = float(vector @ model.beta)
        eta_se = float(np.sqrt(vector @ model.covariance @ vector))
        eta_low, eta_high = _normal_ci(eta, eta_se)
        prediction_rows.append(
            {
                "condition": condition,
                "predicted_accuracy": _marginal_logistic_probability(eta, total_random_variance),
                "ci95_low": _marginal_logistic_probability(eta_low, total_random_variance),
                "ci95_high": _marginal_logistic_probability(eta_high, total_random_variance),
                "prediction_type": ("marginalized_over_participant_and_item_random_intercepts"),
            }
        )
    predictions = pd.DataFrame(prediction_rows)

    def probability_contrast(
        function: Callable[[np.ndarray], float],
    ) -> tuple[float, float, float]:
        estimate = float(function(model.beta))
        gradient = np.zeros_like(model.beta)
        step = 1e-5
        for index in range(len(model.beta)):
            plus = model.beta.copy()
            minus = model.beta.copy()
            plus[index] += step
            minus[index] -= step
            gradient[index] = (function(plus) - function(minus)) / (2 * step)
        standard_error = float(np.sqrt(gradient @ model.covariance @ gradient))
        low, high = _normal_ci(estimate, standard_error)
        return estimate, low, high

    def probability(beta: np.ndarray, condition: str) -> float:
        return _marginal_logistic_probability(
            float(condition_vectors[condition] @ beta), total_random_variance
        )

    contrasts = (
        (
            "average_context_probability_difference",
            probability_contrast(
                lambda beta: (
                    0.5
                    * (
                        probability(beta, "scenario_described_motion")
                        + probability(beta, "scenario_visualized_motion")
                        - probability(beta, "described_motion")
                        - probability(beta, "visualized_motion")
                    )
                )
            ),
        ),
        (
            "average_visual_probability_difference",
            probability_contrast(
                lambda beta: (
                    0.5
                    * (
                        probability(beta, "visualized_motion")
                        + probability(beta, "scenario_visualized_motion")
                        - probability(beta, "described_motion")
                        - probability(beta, "scenario_described_motion")
                    )
                )
            ),
        ),
        (
            "context_probability_difference_described",
            probability_contrast(
                lambda beta: (
                    probability(beta, "scenario_described_motion")
                    - probability(beta, "described_motion")
                )
            ),
        ),
        (
            "context_probability_difference_visualized",
            probability_contrast(
                lambda beta: (
                    probability(beta, "scenario_visualized_motion")
                    - probability(beta, "visualized_motion")
                )
            ),
        ),
        (
            "visual_probability_difference_without_context",
            probability_contrast(
                lambda beta: (
                    probability(beta, "visualized_motion") - probability(beta, "described_motion")
                )
            ),
        ),
        (
            "visual_probability_difference_with_context",
            probability_contrast(
                lambda beta: (
                    probability(beta, "scenario_visualized_motion")
                    - probability(beta, "scenario_described_motion")
                )
            ),
        ),
    )
    probability_contrasts = pd.DataFrame(
        [
            {
                "contrast": name,
                "estimate": values[0],
                "ci95_low": values[1],
                "ci95_high": values[2],
            }
            for name, values in contrasts
        ]
    )
    return FactorialAccuracyResult(
        model=model,
        coefficients=coefficients,
        predictions=predictions,
        probability_contrasts=probability_contrasts,
    )


def factorial_hypothesis_test(
    analysis: FactorialAccuracyResult,
    *,
    hypothesis: str,
    term: str,
    expected_direction: str,
    interpretation: str,
) -> pd.DataFrame:
    """Build one directional H1-H3 test row from the shared model."""
    row = analysis.coefficients.set_index("term").loc[term]
    if expected_direction == "positive":
        direction_met = bool(row["estimate_log_scale"] > 0)
    elif expected_direction == "negative":
        direction_met = bool(row["estimate_log_scale"] < 0)
    else:
        raise ValueError(f"Unknown expected direction {expected_direction!r}")
    return pd.DataFrame(
        [
            {
                "hypothesis": hypothesis,
                "term": term,
                "expected_direction": expected_direction,
                "estimate_log_odds": row["estimate_log_scale"],
                "odds_ratio": row["ratio"],
                "odds_ratio_ci95_low": row["ratio_ci95_low"],
                "odds_ratio_ci95_high": row["ratio_ci95_high"],
                "z": row["z"],
                "p_value_two_sided": row["p_value"],
                "direction_met": direction_met,
                "supported_at_alpha_05": bool(direction_met and row["p_value"] < ALPHA),
                "interpretation": interpretation,
            }
        ]
    )


@dataclass
class AccuracyModerationResult:
    """One condition-by-moderator likelihood-ratio test and both models."""

    test: pd.DataFrame
    full_model: GLMMResult
    reduced_model: GLMMResult


def _make_moderation_design(
    frame: pd.DataFrame, moderator_column: str, include_interaction: bool
) -> tuple[np.ndarray, list[str]]:
    condition, condition_names = _factor_dummies(frame["condition"], CONDITION_NAMES, "condition")
    moderator = frame[moderator_column].to_numpy(dtype=float)
    columns = [np.ones((len(frame), 1)), condition, moderator[:, None]]
    names = ["intercept", *condition_names, moderator_column]
    if include_interaction:
        columns.append(condition * moderator[:, None])
        names.extend([f"{name}:{moderator_column}" for name in condition_names])
    return np.column_stack(columns), names


def fit_accuracy_moderation(
    data: LoadedData,
    *,
    hypothesis: str,
    score: str,
    moderator_label: str,
) -> AccuracyModerationResult:
    """Fit one five-condition accuracy moderation analysis for H5 or H6."""
    reduced_x, reduced_names = _make_moderation_design(
        data.label_trials, score, include_interaction=False
    )
    full_x, full_names = _make_moderation_design(data.label_trials, score, include_interaction=True)
    reduced = fit_crossed_glmm(
        data.label_trials["correct"],
        reduced_x,
        reduced_names,
        data.label_trials["participant_id"],
        data.label_trials["item_id"],
        family="binomial",
    )
    full = fit_crossed_glmm(
        data.label_trials["correct"],
        full_x,
        full_names,
        data.label_trials["participant_id"],
        data.label_trials["item_id"],
        family="binomial",
    )
    statistic, p_value = _lrt(full, reduced, 4)
    test = pd.DataFrame(
        [
            {
                "hypothesis": hypothesis,
                "moderator": moderator_label,
                "score": score,
                "likelihood_ratio_chi_square": statistic,
                "df": 4,
                "p_value": p_value,
                "supported_at_alpha_05": bool(p_value < ALPHA),
                "full_log_likelihood": full.log_likelihood,
                "reduced_log_likelihood": reduced.log_likelihood,
            }
        ]
    )
    return AccuracyModerationResult(
        test=test,
        full_model=full,
        reduced_model=reduced,
    )


def model_diagnostic_row(
    name: str, model: GLMMResult | LMMResult | MultinomialResult
) -> dict[str, object]:
    """Return a common model-diagnostic record for exported tables."""
    base: dict[str, object] = {
        "model": name,
        "model_class": type(model).__name__,
        "converged": model.converged,
        "log_likelihood": model.log_likelihood,
        "n_observations": model.n_observations,
    }
    if isinstance(model, GLMMResult):
        base.update(
            {
                "family": model.family,
                "participant_variance": model.participant_variance,
                "item_variance": model.item_variance,
                "residual_variance": np.nan,
                "dispersion": model.dispersion,
                "message": model.outer_message,
            }
        )
    elif isinstance(model, LMMResult):
        base.update(
            {
                "family": "gaussian",
                "participant_variance": model.participant_variance,
                "item_variance": model.item_variance,
                "residual_variance": model.residual_variance,
                "dispersion": np.nan,
                "message": model.message,
            }
        )
    else:
        base.update(
            {
                "family": "multinomial",
                "participant_variance": np.nan,
                "item_variance": np.nan,
                "residual_variance": np.nan,
                "dispersion": np.nan,
                "message": model.message,
            }
        )
    return base


def factorial_result_tables(
    analysis: FactorialAccuracyResult,
    tests: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build the standalone outputs for the shared H1-H3 analysis."""
    return {
        "h1_h3_hypothesis_tests.csv": tests,
        "h1_h3_glmm_coefficients.csv": analysis.coefficients,
        "h1_h3_participant_random_effects.csv": analysis.model.participant_effect_table(),
        "h1_h3_item_random_effects.csv": analysis.model.item_effect_table(),
        "h1_h3_predicted_accuracy.csv": analysis.predictions,
        "h1_h3_probability_contrasts.csv": analysis.probability_contrasts,
    }
