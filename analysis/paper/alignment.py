"""Item-paired analyses. Dimensions are model, information condition, stimulus, label."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import rankdata

from . import CONDITIONS, EMOTIONS, INPUT, MODELS, SEED, STIM, TEXT, release, save

B = 20000
METRICS = ("JSD", "rho", "modal", "fractional")
# Matched, then cross-format (text predictions vs human viewers).
PAIRS = {
    "S": (0, 0),
    "D": (1, 1),
    "V": (2, 2),
    "SD": (3, 3),
    "SV": (4, 4),
    "DV": (1, 2),
    "SDSV": (3, 4),
}
ORDER = ("S", "D", "V", "SD", "SV")
CONTRASTS = {
    "H2a": ("D", "DV"),
    "H2b": ("SD", "SDSV"),
    "H3": ("SD", "D"),
    "Visual": ("V", "DV"),
    "Visual_S": ("SV", "SDSV"),
}


def holm(values):
    p = np.asarray(values, float)
    ix = p.argsort()
    result = np.empty_like(p)
    result[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(len(p), 0, -1)))
    return result


def load():
    """Read observed item counts and accepted forecasts in original analysis order."""
    s = pd.read_csv(STIM, dtype={"stimulus_id": str}).set_index("stimulus_id")
    assert len(s) == 180 and s.index.is_unique
    s = s.rename(columns={"intended_emotion": "emotion"})
    assert s.emotion.value_counts().to_dict() == dict.fromkeys(EMOTIONS, 15)
    f = pd.read_csv(INPUT / "forecasts.csv", dtype={"stimulus_id": str})
    assert len(f) == 8820 and not f.duplicated(["model", "task", "stimulus_id"]).any()
    p = np.full((len(MODELS), 5, 180, 12), np.nan)
    retry = np.zeros(p.shape[:-1], int)
    vote = np.zeros_like(retry)
    for (model, task), g in f.groupby(["model", "task"]):
        m, t = MODELS.index(model), ORDER.index(task)
        assert len(g) == 180
        g = g.set_index("stimulus_id").loc[s.index]
        total = 100 if model == "GPT-5.5 (100)" else 36
        counts = g[list(EMOTIONS)].to_numpy()
        assert (counts >= 0).all() and (counts.sum(1) == total).all() and g.total.eq(total).all()
        p[m, t] = counts / total
        retry[m, t] = g.retries
        vote[m, t] = g.votes
    assert np.isfinite(p[:12, :, :, 0]).sum() == 8280 and np.isfinite(p[12, :, :, 0]).sum() == 540
    reference = pd.read_csv(INPUT / "human_counts.csv", dtype={"stimulus_id": str})
    assert len(reference) == 900 and not reference.duplicated(["task", "stimulus_id"]).any()
    keys = pd.MultiIndex.from_product([ORDER, s.index])
    counts = (
        reference.set_index(["task", "stimulus_id"])
        .loc[keys, list(EMOTIONS)]
        .to_numpy()
        .reshape(5, 180, 12)
    )
    assert (counts >= 0).all() and (counts.sum((1, 2)) == [6479, 6480, 6480, 6480, 6480]).all()
    assert np.isin(counts.sum(-1), [35, 36]).all()
    # Keep labels contiguous as in the original one-hot arrays. Summation order
    # affects ties in rankings of normalized entropy at machine precision.
    return s, p, retry, vote, np.ascontiguousarray(counts)


def observers(s, counts):
    """Build binary observer arrays for the split and panel analyses."""
    people = np.zeros((5, 36, 180, 12), dtype=np.int8)
    data = release(individual=False)
    for c, g in data.label_trials.groupby("condition"):
        m = CONDITIONS.index(c)
        people[
            m,
            pd.factorize(g.participant_id, sort=True)[0],
            s.index.get_indexer(g.trial_id),
            pd.Categorical(g.selected_emotion, categories=EMOTIONS).codes,
        ] = 1
    assert people.sum() == 32399 and people.sum(-1).max() == 1
    np.testing.assert_array_equal(people.sum(1), counts)
    return people


def norm(a):
    return a / a.sum(axis=-1, keepdims=True)


def ranks(a):
    v = rankdata(a, axis=-1) - 6.5
    mag = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, mag, out=np.full_like(v, np.nan, dtype=float), where=mag > 0)


def jsd(x, y):
    mid = (x + y) / 2
    return (rel_entr(x, mid) + rel_entr(y, mid)).sum(axis=-1) / (2 * np.log(2))


def agreement(x, y):
    tx = x == x.max(axis=-1, keepdims=True)
    ty = y == y.max(axis=-1, keepdims=True)
    return np.stack(
        [
            jsd(x, y),
            (ranks(x) * ranks(y)).sum(-1),
            (tx & ty).any(-1),
            (norm(tx) * norm(ty)).sum(-1),
        ],
        axis=-1,
    )


def pairs(m, p=None):
    """Use the observed task coverage when scoring a particular prediction archive."""
    if p is None:
        return {k: (i, j) for k, (i, j) in PAIRS.items() if i in TEXT or m in (1, 2, 3, 6, 8)}
    complete = np.isfinite(p[m]).all(axis=(1, 2))
    assert np.array_equal(complete, np.isfinite(p[m]).any(axis=(1, 2)))
    return {k: (i, j) for k, (i, j) in PAIRS.items() if complete[i]}


def metrics(m, p, h):
    return {k: agreement(p[m, i], h[j]) for k, (i, j) in pairs(m, p).items()}


def differences(a):
    values = {
        k: (a[first] - a[second]) * [-1, 1, 1, 1]
        for k, (first, second) in CONTRASTS.items()
        if first in a
    }
    values["attenuation"] = values["H2a"] - values["H2b"]
    return values


def resampling(seed, n=180, b=B):
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.ones(n) / n, size=b).astype(float)
    signs = rng.choice([-1.0, 1.0], size=(b, n))
    return weights, signs


def estimate(x, weights, signs=None, one=False):
    # All conditions for an item receive the same resampling weight.
    x = np.asarray(x).reshape(len(x), -1)
    ok = np.isfinite(x)
    raw = np.nan_to_num(x)
    mean = np.nanmean(x, axis=0).mean()
    boot = ((weights @ raw) / (weights @ ok.astype(float))).mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    out = {"n": ok.sum(), "estimate": mean, "low": lo, "high": hi}
    if signs is not None:
        perm = ((signs @ raw) / ok.sum(0)).mean(axis=1)
        extreme = perm >= mean - 1e-14 if one else abs(perm) >= abs(mean) - 1e-14
        out.update(p=(1 + extreme.sum()) / (len(perm) + 1))
    return out


def shuffled(m, p, h, perms):
    # Uniform model rows have no rank order. Shuffle reference stimuli across
    # all items, keeping the model's undefined positions fixed.
    null = np.zeros((len(perms[0]), 4))
    expected = []
    for t, ix in zip(TEXT, perms, strict=True):
        mat = agreement(p[m, t, :, None, :], h[t, None, :, :])
        # Average across all reference items, including the original pairing.
        expected.append(mat.mean(axis=1))
        for start in range(0, len(ix), 500):
            rows = ix[start : start + 500]
            null[start : start + len(rows)] += (
                np.nanmean(mat[np.arange(len(h[t])), rows], axis=1) / 3
            )
    return null, np.stack(expected, axis=1)


def intended(x, true):
    top = x == x.max(axis=1, keepdims=True)
    fractional = norm(top)
    confusion = np.eye(12)[true].T @ fractional
    return {
        "ties": (top.sum(1) > 1).sum(),
        "uniform": top.all(1).sum(),
        "inclusive": top[np.arange(len(x)), true].mean(),
        "fractional": fractional[np.arange(len(x)), true].mean(),
        "target_mass": x[np.arange(len(x)), true].mean(),
        "macro_f1": np.mean(2 * confusion.diagonal() / (confusion.sum(0) + confusion.sum(1))),
    }, confusion


def run(out):
    root = out / "alignment"
    s, p, retry, vote, counts = load()
    h = norm(counts)
    assert np.isfinite(ranks(h)).all()
    true = pd.Categorical(s.emotion, categories=EMOTIONS).codes
    rng = np.random.default_rng(SEED)
    perms = [rng.permuted(np.broadcast_to(np.arange(180), (B, 180)), axis=1) for _ in TEXT]
    weights, signs = resampling(SEED + 1)
    summaries, tests, pred, conf, byitem, comparisons = [], [], [], [], [], []
    values = {}
    for m, name in enumerate([*MODELS, "Human modes"]):
        print(name, flush=True)
        for t in range(5):
            x = h[t] if m == 13 else p[m, t]
            if not np.isfinite(x).all():
                continue
            res, cm = intended(x, true)
            pred.append(
                dict(
                    model=name,
                    task=ORDER[t],
                    **res,
                    retried=(retry[m, t] > 0).sum() if m < 13 else 0,
                    retries=retry[m, t].sum() if m < 13 else 0,
                    votes=(vote[m, t] > 0).sum() if m < 13 else 0,
                )
            )
            for k, e in enumerate(EMOTIONS):
                conf.append(
                    dict(model=name, task=ORDER[t], intended=e, **dict(zip(EMOTIONS, cm[k])))
                )
        if m == 13:
            break
        a = metrics(m, p, h)
        values[m] = a
        for k, arr in a.items():
            byitem.append(
                pd.DataFrame(arr, columns=METRICS).assign(
                    stimulus_id=s.index, model=name, comparison=k
                )
            )
            for j, metric in enumerate(METRICS):
                summaries.append(
                    dict(model=name, comparison=k, metric=metric, **estimate(arr[:, j], weights))
                )
        null, expected = shuffled(m, p, h, perms)
        for j, metric in enumerate(METRICS):
            pooled = np.stack([a[k][:, j] for k in ("S", "D", "SD")], axis=1)
            stat = estimate(pooled, weights)
            summaries.append(dict(model=name, comparison="matched", metric=metric, **stat))
            mu = stat["estimate"]
            direction = -1 if j == 0 else 1
            gain = estimate(direction * (pooled - expected[:, :, j]), weights)
            pval = (1 + np.sum(direction * (null[:, j] - mu) >= -1e-14)) / (B + 1)
            tests.append(
                {
                    "model": name,
                    "hypothesis": "H1",
                    "metric": metric,
                    "baseline": null[:, j].mean(),
                    "null_low": np.quantile(null[:, j], 0.025),
                    "null_high": np.quantile(null[:, j], 0.975),
                    "estimate": direction * (mu - null[:, j].mean()),
                    "conditional_gain": gain["estimate"],
                    "low": gain["low"],
                    "high": gain["high"],
                    "p": pval,
                    "observed": mu,
                    "n": stat["n"],
                }
            )
        for code, arr in differences(a).items():
            for j, metric in enumerate(METRICS):
                tests.append(
                    dict(
                        model=name,
                        hypothesis=code,
                        metric=metric,
                        **estimate(arr[:, j], weights, signs, code.startswith("H")),
                    )
                )
    df = pd.DataFrame(tests)
    main = (df.model != MODELS[12]) & df.metric.isin(["JSD", "rho"])
    for scope, mask in [
        ("primary", main & df.hypothesis.str.startswith("H")),
        ("modality", main & df.hypothesis.str.startswith("Visual")),
        ("attenuation", main & df.hypothesis.eq("attenuation")),
    ]:
        df.loc[mask, "holm"] = holm(df.loc[mask, "p"])
        df.loc[mask, "family"] = scope
    assert df.family.eq("primary").sum() == 96
    for subset, indices, keys in [
        ("text", range(12), ["S", "D", "SD"]),
        ("visual", [i for i in range(12) if {"V", "SV"} <= values[i].keys()], ["V", "SV"]),
    ]:
        for first, second in combinations(indices, 2):
            for j, metric in enumerate(METRICS[:2]):
                arr = np.column_stack(
                    [values[first][k][:, j] - values[second][k][:, j] for k in keys]
                )
                comparisons.append(
                    dict(
                        scope=subset,
                        first=MODELS[first],
                        second=MODELS[second],
                        metric=metric,
                        **estimate(arr * (-1 if j == 0 else 1), weights, signs),
                    )
                )
    tab = pd.DataFrame(comparisons)
    tab["holm"] = tab.groupby("scope").p.transform(holm)
    save(root / "model_pairs.csv", tab)
    save(root / "summaries.csv", summaries)
    save(root / "hypotheses.csv", df)
    save(root / "intended.csv", pred)
    save(root / "confusions.csv", conf)
    save(root / "by_item.csv", pd.concat(byitem))
