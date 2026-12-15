"""Paired bootstrap estimates for Figs. 4a and 5a."""

import numpy as np
import pandas as pd

from . import SEED as ALIGNMENT_SEED
from .alignment import estimate, resampling
from .study import MODELS, SAVED, VISUAL_MODELS, save


def matched_divergence(comparisons):
    """Pair each model with the full human group in the same condition, then difference by item."""
    scores = pd.read_csv(SAVED / "alignment/by_item.csv")
    table = scores.pivot(index="stimulus_id", columns=["model", "comparison"], values="JSD")
    table = table.loc[scores.stimulus_id.unique()]
    assert len(table) == 180
    weights, _ = resampling(ALIGNMENT_SEED + 1)
    rows = []
    means = {}
    for contrast, models in comparisons.items():
        after, before = contrast.split("-")
        changes = {}
        for model in models:
            delta = (table[model, after] - table[model, before]).to_numpy()
            assert np.isfinite(delta).all()
            changes[model] = delta
            rows.append(dict(model=model, contrast=contrast, models=1, **estimate(delta, weights)))
        means[contrast] = np.mean([changes[m] for m in VISUAL_MODELS], axis=0)
    first, second = comparisons
    means[f"({second})-({first})"] = means[second] - means[first]
    for contrast, values in means.items():
        rows.append(
            dict(
                model="Multimodal mean",
                contrast=contrast,
                models=len(VISUAL_MODELS),
                **estimate(values, weights),
            )
        )
    return pd.DataFrame(rows)


def run():
    save(
        matched_divergence({"SD-D": MODELS, "SV-V": VISUAL_MODELS}),
        "fig4_divergence",
        SAVED / "source",
    )
    save(
        matched_divergence({"V-D": VISUAL_MODELS, "SV-SD": VISUAL_MODELS}),
        "fig5_divergence",
        SAVED / "source",
    )
