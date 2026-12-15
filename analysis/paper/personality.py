"""GPT-5.5 personality comparison using the 100-choice forecasts (model H4)."""

import re

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import rankdata

from analysis import EMOTIONS, TIPI_TRAITS

from . import INPUT, release, save

METRICS = ["majority_agreement", "js_divergence", "spearman_rho"]
DRAWS = 20000
SEED = 20260902

POLE_MAP = {"low": "negative", "high": "positive"}
TRAIT_TASKS = {trait: {pole: f"{trait}_{pole}" for pole in POLE_MAP} for trait in TIPI_TRAITS}
PROFILE_PATTERN = re.compile(
    r"^profile_e_(low|high)_a_(low|high)_c_(low|high)_es_(low|high)_o_(low|high)$"
)
PROFILE_POLE_COLUMNS = tuple(f"{trait}_pole" for trait in TIPI_TRAITS)
METRIC_DIRECTIONS = {
    "majority_agreement": 1.0,
    "js_divergence": -1.0,
    "spearman_rho": 1.0,
}


def normalize_rows(values: np.ndarray) -> np.ndarray:
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise ValueError("A response distribution has a non-positive total")
    return values / totals


def top_masks(values: np.ndarray) -> np.ndarray:
    return np.isclose(values, values.max(axis=1, keepdims=True))


def pairwise_js_divergence(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return base-2 JSD for every left/right row pair (range 0 to 1)."""
    return np.square(jensenshannon(left[:, None, :], right[None, :, :], base=2, axis=2))


def pairwise_spearman(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_rank = np.apply_along_axis(rankdata, 1, left)
    right_rank = np.apply_along_axis(rankdata, 1, right)
    left_centered = left_rank - left_rank.mean(axis=1, keepdims=True)
    right_centered = right_rank - right_rank.mean(axis=1, keepdims=True)
    numerator = left_centered @ right_centered.T
    denominator = (
        np.linalg.norm(left_centered, axis=1)[:, None]
        * np.linalg.norm(right_centered, axis=1)[None, :]
    )
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0,
    )


def pairwise_majority_agreement(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return (top_masks(left)[:, None, :] & top_masks(right)[None, :, :]).any(axis=2).astype(float)


def bootstrap_mean_interval(
    values: np.ndarray, rng: np.random.Generator, draws: int
) -> tuple[float, float]:
    n = len(values)
    means = np.empty(draws, dtype=float)
    chunk = 2_000
    for start in range(0, draws, chunk):
        stop = min(draws, start + chunk)
        indices = rng.integers(0, n, size=(stop - start, n))
        means[start:stop] = values[indices].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def sign_flip_test(advantages: np.ndarray, rng: np.random.Generator, draws: int) -> float:
    observed = float(advantages.mean())
    exceedances = 0
    chunk = 2_000
    for start in range(0, draws, chunk):
        size = min(chunk, draws - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(size, len(advantages)))
        null_values = (signs * advantages).mean(axis=1)
        exceedances += int(np.count_nonzero(null_values >= observed - 1e-15))
    return (exceedances + 1) / (draws + 1)


def _profile_from_task(task: str) -> tuple[str, ...]:
    match = PROFILE_PATTERN.fullmatch(task)
    if match is None:
        raise ValueError(f"Invalid full-profile task: {task}")
    return match.groups()


def _profile_label(poles: tuple[str, ...]) -> str:
    return "-".join(pole[0].upper() for pole in poles)


def _human_probabilities(
    human: pd.DataFrame,
    participant_ids: set[str],
    stimulus_order: list[str],
) -> np.ndarray:
    subset = human.loc[human["participant_id"].astype(str).isin(participant_ids)]
    counts = (
        subset.groupby(["trial_id", "selected_emotion"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=stimulus_order, columns=EMOTIONS, fill_value=0)
    )
    totals = counts.sum(axis=1).to_numpy(dtype=int)
    if not np.all(totals == len(participant_ids)):
        raise ValueError("A human reference is incomplete for one or more stimuli")
    return normalize_rows(counts.to_numpy(dtype=float))


def _llm_probabilities(llm: pd.DataFrame, task: str, stimulus_order: list[str]) -> np.ndarray:
    subset = llm.loc[llm["task"].eq(task)].set_index("stimulus_id")
    if set(subset.index) != set(stimulus_order):
        raise ValueError(f"Task {task!r} does not contain the expected stimuli")
    return normalize_rows(subset.loc[stimulus_order, list(EMOTIONS)].to_numpy(dtype=float))


def _score(llm_probabilities: np.ndarray, human_probabilities: np.ndarray) -> dict[str, np.ndarray]:
    diagonal = np.arange(len(llm_probabilities))
    return {
        "majority_agreement": pairwise_majority_agreement(llm_probabilities, human_probabilities)[
            diagonal, diagonal
        ],
        "js_divergence": pairwise_js_divergence(llm_probabilities, human_probabilities)[
            diagonal, diagonal
        ],
        "spearman_rho": pairwise_spearman(llm_probabilities, human_probabilities)[
            diagonal, diagonal
        ],
    }


def _holm_adjust(values: pd.Series) -> pd.Series:
    order = np.argsort(values.to_numpy(dtype=float))
    sorted_values = values.to_numpy(dtype=float)[order]
    adjusted_sorted = np.maximum.accumulate(sorted_values * np.arange(len(values), 0, -1)).clip(
        max=1.0
    )
    adjusted = np.empty(len(values), dtype=float)
    adjusted[order] = adjusted_sorted
    return pd.Series(adjusted, index=values.index)


def _summarize_contrast(
    *,
    strategy: str,
    group: str,
    human_n: int,
    contrast: str,
    first_label: str,
    second_label: str,
    first_scores: dict[str, np.ndarray],
    second_scores: dict[str, np.ndarray],
    rng: np.random.Generator,
    bootstraps: int,
    permutations: int,
    trait: str = "",
    pole: str = "",
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metric in METRICS:
        first = first_scores[metric]
        second = second_scores[metric]
        advantage = METRIC_DIRECTIONS[metric] * (first - second)
        low, high = bootstrap_mean_interval(advantage, rng, bootstraps)
        rows.append(
            {
                "strategy": strategy,
                "group": group,
                "trait": trait,
                "pole": pole,
                "human_n": human_n,
                "contrast": contrast,
                "metric": metric,
                "first_label": first_label,
                "second_label": second_label,
                "first_mean": float(first.mean()),
                "second_mean": float(second.mean()),
                "advantage": float(advantage.mean()),
                "ci_low": low,
                "ci_high": high,
                "p_one_sided": sign_flip_test(advantage, rng, permutations),
                "n_stimuli": len(advantage),
            }
        )
    return rows


def _add_stimulus_rows(
    rows: list[dict[str, object]],
    *,
    strategy: str,
    group: str,
    human_n: int,
    stimulus_order: list[str],
    scores: dict[str, dict[str, np.ndarray]],
    trait: str = "",
    pole: str = "",
) -> None:
    for index, stimulus_id in enumerate(stimulus_order):
        row: dict[str, object] = {
            "strategy": strategy,
            "group": group,
            "trait": trait,
            "pole": pole,
            "human_n": human_n,
            "stimulus_id": stimulus_id,
        }
        for model, model_scores in scores.items():
            for metric in METRICS:
                row[f"{model}_{metric}"] = float(model_scores[metric][index])
        rows.append(row)


def _aggregate_contrasts(
    stimulus_metrics: pd.DataFrame,
    contrasts: pd.DataFrame,
    rng: np.random.Generator,
    bootstraps: int,
    permutations: int,
) -> pd.DataFrame:
    rows = []
    contrast_keys = contrasts[["strategy", "contrast"]].drop_duplicates()
    for strategy, contrast in contrast_keys.itertuples(index=False, name=None):
        definitions = contrasts.loc[
            contrasts["strategy"].eq(strategy) & contrasts["contrast"].eq(contrast)
        ]
        first_label = str(definitions.iloc[0]["first_label"])
        second_label = str(definitions.iloc[0]["second_label"])
        subset = stimulus_metrics.loc[stimulus_metrics["strategy"].eq(strategy)]
        for metric in METRICS:
            first_column = f"{first_label}_{metric}"
            second_column = f"{second_label}_{metric}"
            by_stimulus = subset.groupby("stimulus_id")[[first_column, second_column]].mean()
            first = by_stimulus[first_column].to_numpy(dtype=float)
            second = by_stimulus[second_column].to_numpy(dtype=float)
            advantage = METRIC_DIRECTIONS[metric] * (first - second)
            low, high = bootstrap_mean_interval(advantage, rng, bootstraps)
            rows.append(
                {
                    "strategy": strategy,
                    "contrast": contrast,
                    "metric": metric,
                    "first_label": first_label,
                    "second_label": second_label,
                    "first_mean": float(first.mean()),
                    "second_mean": float(second.mean()),
                    "advantage": float(advantage.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "p_one_sided": sign_flip_test(advantage, rng, permutations),
                    "groups_equal_weighted": int(definitions["group"].nunique()),
                    "n_stimuli": len(advantage),
                }
            )
    return pd.DataFrame(rows)


def run(out):
    human = release().label_trials.query("condition=='described_motion'").copy()
    for trait in TIPI_TRAITS:
        human[trait + "_pole"] = np.select(
            [human[trait] < 4, human[trait] > 4], ["negative", "positive"], default="neutral"
        )
    participants = human[["participant_id", *PROFILE_POLE_COLUMNS]].drop_duplicates()
    assert len(participants) == 36
    generic = pd.read_csv(INPUT / "forecasts.csv", dtype={"stimulus_id": str})
    generic = generic[(generic.total == 100) & (generic.task == "D")].copy()
    generic["task"] = "motion"
    single_tasks = {task for tasks in TRAIT_TASKS.values() for task in tasks.values()}
    single = pd.read_csv(INPUT / "individual/single_trait.csv", dtype={"stimulus_id": str})
    full = pd.read_csv(INPUT / "individual/full_profile.csv", dtype={"stimulus_id": str})
    full_tasks = set(full.task)
    assert set(single.task) == single_tasks and len(full_tasks) == 10
    for frame in [generic, single, full]:
        values = frame[list(EMOTIONS)]
        assert not frame.duplicated(["task", "stimulus_id"]).any()
        assert (values >= 0).all().all() and values.sum(axis=1).eq(100).all()
    stimulus_order = generic.loc[generic["task"].eq("motion"), "stimulus_id"].astype(str).tolist()
    if len(stimulus_order) != 180 or len(set(stimulus_order)) != 180:
        raise ValueError("Expected 180 unique motion stimuli")
    generic_probabilities = _llm_probabilities(generic, "motion", stimulus_order)
    single_probabilities = {
        task: _llm_probabilities(single, task, stimulus_order) for task in single_tasks
    }

    rng = np.random.default_rng(SEED)
    contrast_rows: list[dict[str, object]] = []
    stimulus_rows: list[dict[str, object]] = []

    for trait in TIPI_TRAITS:
        human_pole_column = f"{trait}_pole"
        for pole, human_pole in POLE_MAP.items():
            ids = set(
                participants.loc[participants[human_pole_column].eq(human_pole), "participant_id"]
            )
            human_probabilities = _human_probabilities(human, ids, stimulus_order)
            generic_scores = _score(generic_probabilities, human_probabilities)
            task = TRAIT_TASKS[trait][pole]
            personality_scores = _score(single_probabilities[task], human_probabilities)
            group = f"{trait}_{pole}"
            contrast_rows.extend(
                _summarize_contrast(
                    strategy="single_trait",
                    group=group,
                    trait=trait,
                    pole=pole,
                    human_n=len(ids),
                    contrast="personality_vs_generic",
                    first_label="personality",
                    second_label="generic",
                    first_scores=personality_scores,
                    second_scores=generic_scores,
                    rng=rng,
                    bootstraps=DRAWS,
                    permutations=DRAWS,
                )
            )
            _add_stimulus_rows(
                stimulus_rows,
                strategy="single_trait",
                group=group,
                trait=trait,
                pole=pole,
                human_n=len(ids),
                stimulus_order=stimulus_order,
                scores={"generic": generic_scores, "personality": personality_scores},
            )

    profile_specs = []
    for task in full_tasks:
        poles = _profile_from_task(task)
        human_poles = tuple(POLE_MAP[pole] for pole in poles)
        mask = np.ones(len(participants), dtype=bool)
        for column, human_pole in zip(PROFILE_POLE_COLUMNS, human_poles, strict=True):
            mask &= participants[column].eq(human_pole).to_numpy()
        ids = set(participants.loc[mask, "participant_id"])
        if not ids:
            raise ValueError(f"Full-profile task {task!r} has no matching participants")
        profile_specs.append((task, poles, ids))
    observed_profiles = {
        tuple("low" if pole == "negative" else "high" for pole in row)
        for row in participants.loc[
            participants[list(PROFILE_POLE_COLUMNS)].isin(POLE_MAP.values()).all(axis=1),
            list(PROFILE_POLE_COLUMNS),
        ].itertuples(index=False, name=None)
    }
    prompted_profiles = {poles for _, poles, _ in profile_specs}
    if prompted_profiles != observed_profiles:
        raise ValueError("Full-profile tasks do not match all observed low/high profiles")
    profile_specs.sort(key=lambda item: (-len(item[2]), _profile_label(item[1])))

    for task, poles, ids in profile_specs:
        group = _profile_label(poles)
        human_probabilities = _human_probabilities(human, ids, stimulus_order)
        generic_scores = _score(generic_probabilities, human_probabilities)
        full_scores = _score(_llm_probabilities(full, task, stimulus_order), human_probabilities)
        matching_single_scores = []
        for trait, pole in zip(TIPI_TRAITS, poles, strict=True):
            matching_single_scores.append(
                _score(single_probabilities[TRAIT_TASKS[trait][pole]], human_probabilities)
            )
        single_mean_scores = {
            metric: np.mean([scores[metric] for scores in matching_single_scores], axis=0)
            for metric in METRICS
        }

        common = {
            "strategy": "exact_profile",
            "group": group,
            "human_n": len(ids),
            "rng": rng,
            "bootstraps": DRAWS,
            "permutations": DRAWS,
        }
        contrast_rows.extend(
            _summarize_contrast(
                **common,
                contrast="full_vs_generic",
                first_label="full",
                second_label="generic",
                first_scores=full_scores,
                second_scores=generic_scores,
            )
        )
        contrast_rows.extend(
            _summarize_contrast(
                **common,
                contrast="single_mean_vs_generic",
                first_label="single_mean",
                second_label="generic",
                first_scores=single_mean_scores,
                second_scores=generic_scores,
            )
        )
        contrast_rows.extend(
            _summarize_contrast(
                **common,
                contrast="full_vs_single_mean",
                first_label="full",
                second_label="single_mean",
                first_scores=full_scores,
                second_scores=single_mean_scores,
            )
        )
        _add_stimulus_rows(
            stimulus_rows,
            strategy="exact_profile",
            group=group,
            human_n=len(ids),
            stimulus_order=stimulus_order,
            scores={
                "generic": generic_scores,
                "single_mean": single_mean_scores,
                "full": full_scores,
            },
        )

    contrasts = pd.DataFrame(contrast_rows)
    for indices in contrasts.groupby(["strategy", "contrast", "metric"]).groups.values():
        contrasts.loc[indices, "p_holm"] = _holm_adjust(contrasts.loc[indices, "p_one_sided"])
    contrasts["p_holm"] = contrasts["p_holm"].astype(float)
    stimulus_metrics = pd.DataFrame(stimulus_rows)
    aggregate = _aggregate_contrasts(
        stimulus_metrics,
        contrasts,
        rng,
        DRAWS,
        DRAWS,
    )

    expected_rows = 10 * len(METRICS) + 10 * 3 * len(METRICS)
    if len(contrasts) != expected_rows or len(stimulus_metrics) != 20 * 180:
        raise AssertionError("Unexpected output dimensions")
    expected_advantages = contrasts["metric"].map(METRIC_DIRECTIONS) * (
        contrasts["first_mean"] - contrasts["second_mean"]
    )
    if not np.allclose(
        contrasts["advantage"],
        expected_advantages,
    ):
        raise AssertionError("Contrast direction check failed")

    # Export the same coded summaries as Supplementary Data 2 without group membership.
    mask = contrasts.strategy == "exact_profile"
    codes = {
        v: "Profile " + chr(65 + i) for i, v in enumerate(contrasts.loc[mask, "group"].unique())
    }
    contrasts.loc[mask, "group"] = contrasts.loc[mask, "group"].map(codes)
    save(out / "personality/aggregate.csv", aggregate)
    save(out / "personality/groups.csv", contrasts)
