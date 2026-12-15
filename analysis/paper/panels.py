"""Participant-held-out annotation experiment. Store aggregates, never panel assignments."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from analysis.paper.alignment import ORDER, jsd

from .study import DATA, MODELS, SEED, VISUAL, inputs, save


def partition(people, t):
    rng = np.random.default_rng(SEED + t)
    order = rng.random((1000, 36)).argsort(axis=1).argsort(axis=1)

    def count(k):
        mask = order < k
        assert np.all(mask.sum(1) == k)
        return (mask.astype(float) @ people[t].reshape(36, -1)).reshape(-1, 180, 12)

    train = count(18)
    ref = people[t].sum(0) - train
    assert np.all(ref.sum(-1) == 18) and np.all(train.sum(-1) == 18)
    return ref / 18, count


def losses(x, y):
    # Average multiclass Brier across the held-out people, plus JS divergence to their histogram.
    return np.stack([1 + (x * (x - 2 * y)).sum(-1), jsd(x, y)], axis=-1)


def run(t):
    _, p, people, *_ = inputs(individual=True)
    y, count = partition(people, t)
    w = np.random.default_rng(SEED + 100).multinomial(180, np.full(180, 1 / 180), size=20000) / 180
    rows = []
    methods = [(m, t) for m in (VISUAL if t in [2, 4] else range(12))]
    if t in [2, 4]:
        methods.extend((m, t - 1) for m in range(12))
    only = {(m, u): losses(p[m, u], y) for m, u in methods}

    def record(tag, source, k, a, v, raw, smooth=None, model=None):
        for j, metric in enumerate(["Brier", "JSD"]):
            z = v[..., j]
            row = {
                "reference": ORDER[t],
                "source": source,
                "model": tag,
                "n": k,
                "weight": a,
                "metric": metric,
                "loss": z.mean(),
            }
            for name, base in [("panel", raw), ("smooth", smooth), ("model", model)]:
                if base is None:
                    continue
                d = base[..., j] - z
                lo, hi = np.quantile(w @ d.mean(0), [0.025, 0.975])
                pl, ph = np.quantile(d.mean(1), [0.025, 0.975])
                row.update(
                    {
                        name + "_gain": d.mean(),
                        name + "_low": lo,
                        name + "_high": hi,
                        name + "_split_low": pl,
                        name + "_split_high": ph,
                    }
                )
            rows.append(row)

    for k in [3, 6, 12, 18]:
        print(ORDER[t], k, flush=True)
        x = count(k)
        prior = (x.sum(axis=1, keepdims=True) - x) / (179 * k)
        assert np.allclose(prior.sum(-1), 1)
        raw = losses(x / k, y)
        record("Panel", ORDER[t], k, 0, raw, raw)
        for m, u in methods:
            record(MODELS[m], ORDER[u], k, "only", only[m, u], raw)
        for a in (1, 3, 6):
            smooth = losses((x + a * prior) / (k + a), y)
            record("Smoothing", ORDER[t], k, a, smooth, raw)
            for m, u in methods:
                z = losses((x + a * p[m, u]) / (k + a), y)
                record(MODELS[m], ORDER[u], k, a, z, raw, smooth, only[m, u])
    return rows


def calculate():
    with ProcessPoolExecutor(max_workers=2) as pool:
        save(
            [r for block in pool.map(run, [1, 2, 3, 4]) for r in block],
            "panels",
            DATA / "annotation",
        )
