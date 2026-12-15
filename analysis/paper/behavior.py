"""Exploratory crossed-intercept regressions, one slope per model and presentation format."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from analysis.paper import CONDITIONS, release
from analysis.paper.alignment import holm
from analysis.protocol_analysis_shared import fit_crossed_glmm, fit_crossed_lmm
from analysis.protocol_data import zscore

from .study import MODELS, VISUAL, entropy, inputs, save


def fit(f, outcome):
    if outcome == "time":
        f = f[f.rt_ms.between(1, 240000)]
    design = pd.get_dummies(
        f[["condition", "intended_emotion"]].astype(str), drop_first=True, dtype=float
    )
    design.insert(0, "intercept", 1.0)
    design["order"] = zscore(f.trial_order)
    design["task"] = f.response_mode_index - 0.5
    design["entropy"] = f.entropy
    args = (design.to_numpy(), list(design), f.participant_id, f.item_id)
    if outcome == "time":
        model = fit_crossed_lmm(np.log(f.rt_ms / 1000), *args, reml=True)
    else:
        model = fit_crossed_glmm(f.answer_changes, *args, family="negative_binomial")
    b = model.beta[-1]
    se = np.sqrt(model.covariance[-1, -1])
    lo, change, hi = 100 * np.expm1(0.1 * (b + se * np.array([-1.96, 0, 1.96])))
    assert model.converged
    return {
        "outcome": outcome,
        "n": len(f),
        "beta": b,
        "se": se,
        "p": 2 * norm.sf(abs(b / se)),
        "pct": change,
        "low": lo,
        "high": hi,
        "converged": model.converged,
        "participant_var": model.participant_variance,
        "item_var": model.item_variance,
        "dispersion": getattr(model, "dispersion", None),
    }


def run():
    s, p, *_ = inputs()
    labels = release().label_trials
    rows = []
    for kind, conditions, models in [
        ("description", [1, 3], range(12)),
        ("animation", [2, 4], VISUAL),
    ]:
        for m in models:
            f = labels[labels.condition.isin([CONDITIONS[t] for t in conditions])].copy()
            assert len(f) == 12960
            f["entropy"] = entropy(
                p[
                    m,
                    f.condition.map({c: t for t, c in enumerate(CONDITIONS)}).values,
                    s.index.get_indexer(f.trial_id),
                ]
            )
            print(kind, MODELS[m])
            for outcome in ["changes", "time"]:
                rows.append(dict(model=MODELS[m], format=kind, **fit(f, outcome)))
    d = pd.DataFrame(rows)
    d["holm"] = holm(d.p)
    save(d, "behavior")


if __name__ == "__main__":
    run()
