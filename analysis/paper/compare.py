"""Paired effects, distribution changes and discrimination of ambiguous items."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analysis.paper.alignment import ORDER, holm

from .panels import partition
from .study import CONTRASTS, MEASURES, MODELS, SEED, VISUAL, entropy, inputs, measured, save


def change_scores(x, y):
    den = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    cos = np.divide((x * y).sum(-1), den, out=np.full_like(den, np.nan), where=den > 1e-14)
    return {"cosine": cos, "mae": np.abs(x - y).mean(-1)}


def ambiguity_scores(x, y):
    out = {}
    for metric, a, b in [("entropy", entropy(x), entropy(y)), ("top", x.max(-1), y.max(-1))]:
        r, s = [rankdata(v, axis=-1) for v in (a, b)]
        r = r - r.mean(-1, keepdims=True)
        s = s - s.mean(-1, keepdims=True)
        den = np.linalg.norm(r, axis=-1) * np.linalg.norm(s, axis=-1)
        out[metric + "_rho"] = np.divide(
            (r * s).sum(-1), den, out=np.full_like(den, np.nan), where=den > 0
        )
        out[metric + "_mae"] = np.abs(a - b).mean(-1)
    return out


def summary(x):
    return {
        "estimate": np.nanmean(x),
        "low": np.nanquantile(x, 0.025),
        "high": np.nanquantile(x, 0.975),
        "n_valid": np.isfinite(x).sum(),
    }


def run():
    _, p, people, h, true = inputs(individual=True)
    rng = np.random.default_rng(SEED)
    B = 20000
    weights = rng.multinomial(180, np.full(180, 1 / 180), size=B) / 180
    obs = {}
    new = []
    halves = {}
    amb = []
    vectors = []
    for t in [1, 2, 3, 4]:
        ref, count = partition(people, t)
        halves[t] = (count(18) / 18, ref)
        for key, value in ambiguity_scores(*halves[t]).items():
            amb.append(dict(model="Human halves", task=ORDER[t], metric=key, **summary(value)))
        # Identical participants across all 180 items of a condition in each resample.
        estimates = []
        for w in np.split(weights, 80):
            pp = rng.multinomial(36, np.full(36, 1 / 36), size=len(w)) / 36
            samp = (pp @ people[t].reshape(36, -1)).reshape(len(w), 180, 12)
            estimates.append(np.einsum("bi,bik->bk", w, measured(samp, true)))
        obs[t] = np.concatenate(estimates)
        ix = np.random.default_rng(SEED + 50).integers(0, 180, (2000, 180))
        for m in VISUAL if t in (2, 4) else range(12):
            a = p[m, t]
            scores = ambiguity_scores(a, h[t])
            draws = ambiguity_scores(a[ix], h[t][ix])
            for key, est in scores.items():
                row = summary(draws[key])
                row["estimate"] = est
                amb.append(dict(model=MODELS[m], task=ORDER[t], metric=key, **row))
    save(amb, "ambiguity")
    signs = np.random.default_rng(SEED + 71).choice([-1.0, 1.0], size=(B, 180))
    for name, (t, u) in CONTRASTS.items():
        dh = h[t] - h[u]
        dif = measured(h[t], true) - measured(h[u], true)
        human = dif.mean(0)
        boot = obs[t] - obs[u]
        for key, v in change_scores(*[halves[t][i] - halves[u][i] for i in (0, 1)]).items():
            vectors.append(
                dict(
                    model="Human halves",
                    contrast=name,
                    metric=key,
                    valid_items=np.isfinite(v).sum(axis=1).mean(),
                    **summary(np.nanmean(v, axis=1)),
                )
            )
        for m in range(12) if t == 3 else VISUAL:
            a, b = p[m, t], p[m, u]
            for key, v in change_scores(a - b, dh).items():
                row = summary((weights @ np.nan_to_num(v)) / (weights @ np.isfinite(v)))
                row.update(estimate=np.nanmean(v), valid_items=np.isfinite(v).sum())
                vectors.append(dict(model=MODELS[m], contrast=name, metric=key, **row))
            dm = measured(a, true) - measured(b, true)
            model = dm.mean(0)
            d = model - human
            draw = weights @ dm
            gap = draw - boot
            for j, key in enumerate(MEASURES):
                row = {
                    "model": MODELS[m],
                    "contrast": name,
                    "metric": key,
                    "human": human[j],
                    "prediction": model[j],
                    "gap": d[j],
                }
                for k, z in [("human", boot), ("prediction", draw), ("gap", gap)]:
                    row[k + "_low"], row[k + "_high"] = np.quantile(z[:, j], [0.025, 0.975])
                # Conditional test of item contrasts on the observed human histograms.
                row["p_item"] = (
                    1 + (np.abs(signs @ (dm - dif)[:, j] / 180) >= abs(d[j]) - 1e-14).sum()
                ) / (B + 1)
                new.append(row)
    effects = pd.DataFrame(new)
    assert len(effects) == (len(MODELS) + 3 * len(VISUAL)) * len(MEASURES)
    effects["holm_item"] = holm(effects.p_item)
    save(effects, "effects")
    save(vectors, "changes")


if __name__ == "__main__":
    run()
