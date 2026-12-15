"""Paired count, response-format, benchmark, participant and item checks."""

import numpy as np
import pandas as pd
from scipy.special import entr

from . import EMOTIONS, MODELS, TEXT, release, save
from .alignment import (
    CONTRASTS,
    METRICS,
    ORDER,
    agreement,
    differences,
    estimate,
    holm,
    jsd,
    load,
    metrics,
    norm,
    observers,
    pairs,
    ranks,
    resampling,
)


def counts(root, p, h, weights):
    a, b = metrics(0, p, h), metrics(12, p, h)
    rows = []
    for key in ["S", "D", "SD", "DV", "SDSV", "matched", *differences(a)]:
        for j, metric in enumerate(METRICS):

            def arr(obj, key=key, j=j):
                if key == "matched":
                    return np.column_stack([obj[k][:, j] for k in ["S", "D", "SD"]])
                return (obj[key] if key in obj else differences(obj)[key])[:, j]

            x, y = arr(a), arr(b)
            rows.append(
                dict(
                    comparison=key,
                    metric=metric,
                    mean36=x.mean(),
                    mean100=y.mean(),
                    **estimate(x - y, weights),
                )
            )
    save(root / "count_contrasts.csv", rows)
    save(
        root / "count_similarity.csv",
        [
            dict(task=ORDER[t], metric=k, **estimate(agreement(p[0, t], p[12, t])[:, j], weights))
            for t in TEXT
            for j, k in enumerate(METRICS)
        ],
    )


def concentration(root, p, h, weights):
    """Exploratory changes in dispersion within source, paired by item."""
    rows = []
    for name, dist in zip(["Readers", *MODELS[:12]], [h, *p[:12]], strict=True):
        x = dist[[1, 3]]
        for measure, data in [
            ("entropy", entr(x).sum(-1) / np.log(12)),
            ("top_share", x.max(-1)),
        ]:
            rows.append(
                dict(
                    source=name,
                    measure=measure,
                    D=data[0].mean(),
                    SD=data[1].mean(),
                    **estimate(data[1] - data[0], weights),
                )
            )
    save(root / "concentration.csv", rows)


def subsets(root, s, p, h, retry, vote, wording):
    rows = []
    for m, name in enumerate(MODELS[:12]):
        a = metrics(m, p, h)
        measures = {**a, **differences(a)}
        for code, arr in measures.items():
            if code in a:
                tasks = [pairs(m, p)[code][0]]
            elif code == "attenuation":
                tasks = [1, 3]
            else:
                tasks = [pairs(m, p)[k][0] for k in CONTRASTS[code]]
            masks = {
                "all": np.ones(180, bool),
                "first": ~retry[m, tasks].any(axis=0),
                "exclude_votes": ~vote[:, tasks].any(axis=(0, 1)),
                "original_wording": ~wording,
                "common_defined": np.isfinite(p[:, tasks, 0, 0]).all(axis=1),
            }
            relevant = np.flatnonzero(masks.pop("common_defined"))
            masks["common_defined"] = (np.ptp(p[relevant][:, tasks], axis=-1) > 0).all(axis=(0, 1))
            masks["no_explicit_cue"] = ~s.index.isin(["5686d7ee", "c965146e"])
            for actor in s["performer_id"].unique():
                masks["omit_" + actor] = (s["performer_id"] != actor).to_numpy()
            for check, mask in masks.items():
                x = arr[mask]
                rows.append(
                    dict(
                        model=name,
                        comparison=code,
                        subset=check,
                        n=len(x),
                        rho_n=np.isfinite(x[:, 1]).sum(),
                        **dict(zip(METRICS, np.nanmean(x, axis=0))),
                    )
                )
            zero = {k: np.nan_to_num(v) for k, v in a.items()}
            z = zero.get(code) if code in zero else differences(zero)[code]
            rows.append(
                dict(
                    model=name,
                    comparison=code,
                    subset="zero_rho",
                    n=180,
                    rho_n=180,
                    **dict(zip(METRICS, z.mean(axis=0))),
                )
            )
    save(root / "robustness.csv", rows)


def splits(root, p, people):
    rng = np.random.default_rng(20260821)
    rows = []
    for t in range(5):
        mask = (rng.random((1000, 36)).argsort(1) < 18).astype(float)
        x = (mask @ people[t].reshape(36, -1)).reshape(1000, 180, 12)
        other = people[t].sum(axis=0) - x
        a, b = norm(x), norm(other)
        # The missing label produces one 17-person cell in one half.
        score = agreement(a, b)[:, :, :2].mean(axis=1)
        ra, rb = ranks(a), ranks(b)

        def store(tag, comparison, values, score=score):
            for j, metric in enumerate(METRICS[:2]):
                v = values[:, j]
                delta = (v - score[:, j]) * (-1 if j == 0 else 1)
                rows.append(
                    {
                        "model": tag,
                        "comparison": comparison,
                        "metric": metric,
                        "human": score[:, j].mean(),
                        "mean": v.mean(),
                        "p025": np.quantile(v, 0.025),
                        "p975": np.quantile(v, 0.975),
                        "advantage": delta.mean(),
                        "adv_p025": np.quantile(delta, 0.025),
                        "adv_p975": np.quantile(delta, 0.975),
                    }
                )

        store("Human halves", ORDER[t], score)
        for m, name in enumerate(MODELS[:12]):
            for k, (u, v) in pairs(m, p).items():
                if v != t:
                    continue
                y = p[m, u]
                d = (jsd(y, a) + jsd(y, b)).mean(axis=1) / 2
                r = np.nanmean((ranks(y) * ((ra + rb) / 2)).sum(-1), axis=1)
                store(name, k, np.column_stack((d, r)))
    save(root / "splits.csv", rows)


def crossing(root, s, p, people, h):
    # Use common sampled item indices for all benchmarks and systems in each draw.
    rng = np.random.default_rng(20261212)
    b = 1000
    weights = rng.multinomial(180, np.ones(180) / 180, size=b)
    human = np.empty((5, b, 180, 12))
    for t in range(5):
        w = rng.multinomial(36, np.ones(36) / 36, size=b)
        human[t] = norm((w @ people[t].reshape(36, -1)).reshape(b, 180, 12))
    ref_ranks = ranks(human)
    true = pd.Categorical(s.emotion, categories=EMOTIONS).codes
    acc = np.array([(human[t, :, np.arange(180), true].T * weights).sum(1) / 180 for t in range(5)])
    contrasts = np.array([[0, -0.5, -0.5, 0.5, 0.5], [0, -0.5, 0.5, -0.5, 0.5], [0, 1, -1, -1, 1]])
    rows = []

    def store(tag, key, metric, vals):
        rows.append(
            {
                "model": tag,
                "comparison": key,
                "metric": metric,
                "mean": vals.mean(),
                "low": np.quantile(vals, 0.025),
                "high": np.quantile(vals, 0.975),
            }
        )

    for k, v in zip(["context", "visual", "interaction"], contrasts @ acc):
        store("Participants", k, "probability", v)
    for m, name in enumerate(MODELS[:12]):
        raw = {}
        for k, (i, t) in pairs(m, p).items():
            x = p[m, i]
            raw[k] = np.stack([jsd(x, human[t]), (ranks(x) * ref_ranks[t]).sum(axis=-1)], axis=-1)
        ext = {
            k: (raw[first] - raw[second]) * [-1, 1]
            for k, (first, second) in CONTRASTS.items()
            if first in raw
        }
        ext["attenuation"] = ext["H2a"] - ext["H2b"]
        vals = {}
        for k, v in {**raw, **ext}.items():
            vals[k] = np.nansum(v * weights[..., None], axis=1) / (
                np.isfinite(v) * weights[..., None]
            ).sum(axis=1)
        vals["matched"] = np.mean([vals[k] for k in ("D", "S", "SD")], axis=0)
        for k, v in vals.items():
            for j, metric in enumerate(METRICS[:2]):
                store(name, k, metric, v[:, j])
    save(root / "participant_item_bootstrap.csv", rows)


def run(out):
    root = out / "sensitivity"
    s, p, retry, vote, counts_array = load()
    h = norm(counts_array)
    weights, _ = resampling(20260916)
    concentration(root, p, h, weights)
    counts(root, p, h, weights)
    wording = s.wording_changed.to_numpy()
    subsets(root, s, p, h, retry, vote, wording)
    rows = []
    for j, metric in enumerate(METRICS[:2]):
        v = agreement(h[1], h[2])[:, j]
        w = agreement(h[3], h[4])[:, j]
        rows.append(
            dict(
                metric=metric,
                without=v.mean(),
                with_scenario=w.mean(),
                **estimate((w - v) * (-1 if j == 0 else 1), weights),
            )
        )
    save(root / "human_convergence.csv", rows)
    clusters = []
    for lang, col in [
        ("en", "scenario_en"),
        ("ja", "scenario_ja"),
    ]:
        codes, groups = pd.factorize(s[col])
        wg, _ = resampling(20260917, len(groups))
        for m, name in enumerate(MODELS[:12]):
            a = metrics(m, p, h)
            for key, v in {**a, **differences(a)}.items():
                if key not in ("H2b", "H3", "attenuation", "S"):
                    continue
                for j, metric in enumerate(METRICS[:2]):
                    clusters.append(
                        dict(
                            language=lang,
                            groups=len(groups),
                            model=name,
                            comparison=key,
                            metric=metric,
                            **estimate(v[:, j], wg[:, codes]),
                        )
                    )
    save(root / "scenario_clusters.csv", clusters)
    precision(out, root, p, h)


def run_ratings(out):
    root = out / "sensitivity"
    s, p, _, _, counts_array = load()
    wording = s.wording_changed.to_numpy()
    h = norm(counts_array)
    people = observers(s, counts_array)
    print("Split halves", flush=True)
    splits(root, p, people)
    print("Participant and stimulus uncertainty", flush=True)
    crossing(root, s, p, people, h)
    data = release(individual=False)
    labels = data.label_trials
    from dataclasses import replace

    from analysis.protocol_analysis_shared import fit_factorial_accuracy

    for label, exclude in [("wording", s.index[wording]), ("cues", ["5686d7ee", "c965146e"])]:
        fit = fit_factorial_accuracy(
            replace(data, label_trials=labels[~labels.trial_id.isin(exclude)])
        )
        save(root / (label + "_factorial.csv"), fit.probability_contrasts)


def precision(out, root, p, h):
    tests = pd.read_csv(out / "alignment/hypotheses.csv")
    main = tests[tests.family == "primary"].copy()
    rng = np.random.default_rng(20261213)
    arrays = [differences(metrics(m, p, h)) for m in range(12)]
    # H1 p-values already at the Monte Carlo floor. Refine all 72 sign-flip tests.
    mask = main.hypothesis != "H1"
    block = np.column_stack(
        [
            arrays[MODELS.index(r.model)][r.hypothesis][:, METRICS.index(r.metric)]
            for r in main[mask].itertuples()
        ]
    )
    block = np.nan_to_num(block)
    extremes = np.zeros(block.shape[1])
    for _ in range(100):
        extremes += (
            (rng.choice([-1.0, 1.0], size=(5000, 180)) @ block) >= block.sum(0) - 1e-12
        ).sum(0)
    main["refined_p"] = main.p
    main.loc[mask, "refined_p"] = (1 + extremes) / 500001
    main["refined_holm"] = holm(main.refined_p)
    save(root / "precision.csv", main)
