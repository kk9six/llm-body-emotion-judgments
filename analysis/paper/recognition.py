"""Paired 2 x 2 comparisons of observed modal recognition, conditional on the saved groups."""

import numpy as np
import pandas as pd

from analysis.paper.alignment import ORDER, holm

from .study import DATA, MODELS, OUT, SAVED, SEED, VISUAL, VISUAL_MODELS, inputs, measured, save

SOURCES = ("Human modes", *VISUAL_MODELS)
TERMS = ("scenario", "format", "interaction")
# Columns D, V, SD, SV. The interaction is the gain for V minus the gain for D.
CONTRASTS = np.array([[-0.5, -0.5, 0.5, 0.5], [-0.5, 0.5, -0.5, 0.5], [1, -1, -1, 1]])
BOOT = 20_000
FLIPS = 100_000


def factorial(scores):
    """Return per-item effects and model-minus-human gaps, with people in the first row."""
    changes = CONTRASTS @ scores
    return np.concatenate([changes, changes[1:] - changes[:1]])


def bootstrap_weights(n):
    rng = np.random.default_rng(SEED + 110)
    return rng.multinomial(n, np.full(n, 1 / n), size=BOOT) / n


def mean_effects(description_gains, complete, weights):
    """Equal weight per model, paired resampling across models, conditions and people."""
    full = CONTRASTS @ complete
    human = full[0].copy()
    model_mean = full[1:].mean(axis=0)
    # Descriptions provide the same scenario contrast for all twelve models.
    human[0] = description_gains[0]
    model_mean[0] = description_gains[1:].mean(axis=0)
    frame = pd.DataFrame({"term": TERMS, "models": [len(MODELS), len(VISUAL), len(VISUAL)]})
    for column, scores in (("estimate", model_mean), ("human", human), ("gap", model_mean - human)):
        prefix = "" if column == "estimate" else column + "_"
        frame[column] = scores.mean(axis=1)
        low, high = np.quantile(weights @ scores.T, [0.025, 0.975], axis=0)
        frame[prefix + "low"], frame[prefix + "high"] = low, high
    return frame


def summarize(contrasts, weights):
    # Each row is one contrast. Match items across sources and all four conditions.
    obs = contrasts.mean(axis=1)
    n = contrasts.shape[1]
    low, high = np.quantile(weights @ contrasts.T, [0.025, 0.975], axis=0)
    rng = np.random.default_rng(SEED + 111)
    count = np.zeros(len(obs), dtype=int)
    for start in range(0, FLIPS, 2000):
        signs = rng.choice([-1.0, 1.0], size=(min(FLIPS - start, 2000), n))
        draws = signs @ contrasts.T / n
        count += (np.abs(draws) >= np.abs(obs) - 1e-12).sum(axis=0)
    p = (count + 1) / (FLIPS + 1)
    return pd.DataFrame({"estimate": obs, "low": low, "high": high, "p": p, "holm": holm(p)})


def run():
    assert list(ORDER) == ["S", "D", "V", "SD", "SV"]
    _, forecasts, _, human, intended = inputs()
    rows = pd.read_csv(SAVED / "alignment/intended.csv")
    rows = rows[rows.model.isin([*MODELS, "Human modes"])]
    accuracy = rows[["model", "task", "fractional", "ties"]].copy()
    assert len(accuracy) == 51
    weights = bootstrap_weights(len(intended))
    accuracy[["low", "high"]] = np.nan
    for name, dist in zip(["Human modes", *MODELS], [human, *forecasts], strict=True):
        for t, task in enumerate(ORDER):
            if np.isfinite(dist[t]).all():
                scores = measured(dist[t], intended)[:, 1]
                match = (accuracy.model == name) & (accuracy.task == task)
                accuracy.loc[match, ["low", "high"]] = np.quantile(weights @ scores, [0.025, 0.975])
    descriptions = np.concatenate([human[None], forecasts])[:, [1, 3]]
    gains = np.diff(measured(descriptions, intended)[..., 1], axis=1)[:, 0]
    distributions = np.concatenate([human[None], forecasts[list(VISUAL)]])[:, 1:]
    scores = measured(distributions, intended)[..., 1]
    save(mean_effects(gains, scores, weights), "fig6_effects", DATA / "source")
    contrasts = factorial(scores).reshape(-1, len(intended))
    results = summarize(contrasts, weights)
    labels = [
        (kind, name, term)
        for kind, names in (("effect", SOURCES), ("gap", VISUAL_MODELS))
        for name in names
        for term in TERMS
    ]
    assert len(labels) == len(results) == 33
    keys = pd.DataFrame(labels, columns=["comparison", "source", "term"])
    save(pd.concat([keys, results], axis=1), "modal_effects", OUT)
    save(accuracy, "fig6_accuracy", DATA / "source")


if __name__ == "__main__":
    run()
