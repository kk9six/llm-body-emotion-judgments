"""Compare modal recognition against the two reference labels."""

import numpy as np
import pandas as pd

from analysis.paper.alignment import ORDER

from .recognition import bootstrap_weights
from .study import DATA, MODELS, VISUAL, inputs

OUT = DATA / "source"
CONDITIONS = dict(
    zip(
        ORDER,
        ["Scenario", "Description", "Animation", "Scenario + description", "Scenario + animation"],
        strict=True,
    )
)
V = list(VISUAL)


def item_scores():
    """Calculate both scores from the same counts. Missing inputs remain missing."""
    _, predictions, votes, _, intended = inputs()
    model_counts = np.rint(36 * predictions)
    valid = np.isfinite(model_counts).all(axis=(-1, -2))
    assert valid.sum() == 46
    n = len(intended)
    assert n == 180
    human_top = votes == votes.max(-1, keepdims=True)
    human_ties = human_top.sum(-1) > 1
    # Do not select ties by label order. This is the expected match probability
    # under an independent uniform draw from each set of leading labels.
    both = np.full((*valid.shape, n, 2), np.nan)
    tie_counts = {}
    for m, t in zip(*np.where(valid), strict=True):
        key = MODELS[m], ORDER[t]
        counts = model_counts[m, t]
        assert np.all(counts.sum(1) == 36)
        top = counts == counts.max(axis=1, keepdims=True)
        ntop = top.sum(1)
        ntarget = human_top[t].sum(1)
        same = (top & human_top[t]).sum(1)
        human = same / (ntop * ntarget)
        performed = top[np.arange(n), intended] / ntop
        both[m, t] = np.stack([human, performed], axis=-1)
        tie_counts[key] = (int(human_ties[t].sum()), int((ntop > 1).sum()))
    return both, valid, human_ties, tie_counts


def compare():
    scores, valid, ties, tie_counts = item_scores()
    n = scores.shape[2]
    weights = bootstrap_weights(n)

    def summarize(values):
        assert values.shape == (n, 2) and np.isfinite(values).all()
        # Values in percent for accuracy and percentage points for differences.
        data = 100 * np.column_stack((values, values[:, 0] - values[:, 1]))
        values = data.mean(0)
        limits = np.quantile(weights @ data, [0.025, 0.975], axis=0)
        row = {}
        for i, name in enumerate(("human_vote", "intended", "difference")):
            row[name] = values[i]
            row[name + "_low"], row[name + "_high"] = limits[:, i]
        return row

    rows = []
    for m, t in zip(*np.where(valid), strict=True):
        model, task = MODELS[m], ORDER[t]
        nh, nm = tie_counts[model, task]
        rows.append(
            dict(
                model=model,
                task=task,
                condition=CONDITIONS[task],
                n=n,
                **summarize(scores[m, t]),
                human_ties=nh,
                model_ties=nm,
                unique_human_vote=100 * scores[m, t, ~ties[t], 0].mean(),
            )
        )
    cells = pd.DataFrame(rows)
    # Forecast-weighted pooling. Resample a performance jointly across all
    # observers' groups, conditions and models, keeping the observed votes fixed.
    groups = []

    def group(key, models, arr):
        group_values = arr.reshape(-1, n, 2)
        groups.append(
            dict(
                condition=key,
                models=models,
                forecasts=len(group_values) * n,
                **summarize(group_values.mean(0)),
            )
        )

    for t, task in enumerate(ORDER):
        group(task, int(valid[:, t].sum()), scores[valid[:, t], t])
    group("All available forecasts", 12, scores[valid])
    group("Matched text (S, D, SD)", 12, scores[:, [0, 1, 3]])
    group("All five conditions (complete models)", 5, scores[V])
    for t in (1, 3):
        group(ORDER[t] + " (complete models)", 5, scores[V, t])

    # Same design as Fig. 6. The interaction subtracts the description gain
    # for the five complete models, not the description gain for all twelve.
    def change(name, arr):
        return dict(contrast=name, models=len(arr), **summarize(arr.mean(0)))

    desc = scores[:, 3] - scores[:, 1]
    anim = scores[V, 4] - scores[V, 2]
    fmt = ((scores[V, 2] - scores[V, 1]) + (scores[V, 4] - scores[V, 3])) / 2
    interaction = anim - desc[V]
    effects = pd.DataFrame(
        [
            change("SD - D", desc),
            change("Mean animation - description", fmt),
            change("(SV - V) - (SD - D)", interaction),
            change("SD - D", desc[V]),
            change("SV - V", anim),
        ]
    )
    unique = ~ties[np.where(valid)[1]]
    summary = pd.DataFrame(groups)
    print(
        f"Unique human winners: {int(unique.sum())} forecasts, {100 * scores[valid][unique, 0].mean():.2f}%"
    )
    return cells, summary, effects


def main():
    cells, summary, effects = compare()
    OUT.mkdir(parents=True, exist_ok=True)
    for df, name in [(cells, "by_model"), (summary, "summary"), (effects, "effects")]:
        df.to_csv(OUT / f"fig6_vote_{name}.csv", index=False, float_format="%.8f")
    print(summary.round(3).to_string(index=False))
    print(effects.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
