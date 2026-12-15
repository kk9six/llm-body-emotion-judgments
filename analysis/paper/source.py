"""Build the 25 Source Data tables from recomputed estimates and observed counts."""

import numpy as np
import pandas as pd

from . import CONDITIONS, EMOTIONS, OUTPUT, TIPI_TRAITS, release, save
from .alignment import ORDER
from .study import MODELS, entropy, inputs

SOURCE = OUTPUT / "source"


def counts():
    stimuli, p, counts, h, target = inputs()
    examples = []
    confusion = []
    figure = []
    for t, task in enumerate(ORDER):
        for i in ["8a91000e", "a0968a2d"]:
            j = stimuli.index.get_loc(i)
            examples.append(
                {
                    "intended": stimuli.loc[i, "emotion"],
                    "condition": CONDITIONS[t],
                    **dict(zip(EMOTIONS, counts[t, j], strict=True)),
                }
            )
        matrix = np.eye(12, dtype=int)[target].T @ counts[t]
        for label, row in zip(EMOTIONS, matrix, strict=True):
            confusion.append(
                dict(task=task, intended=label, **dict(zip(EMOTIONS, row, strict=True)))
            )
    j = stimuli.index.get_loc("8a91000e")
    for name, dist in [
        ("Human observers", counts),
        ("GPT-6.2 Astra", np.rint(36 * p[1]).astype(int)),
    ]:
        for t, task in enumerate(ORDER):
            figure.append(
                dict(group=name, task=task, **dict(zip(EMOTIONS, dist[t, j], strict=True)))
            )
    save(SOURCE / "fig1.csv", figure)
    save(
        SOURCE / "supp1_examples.csv",
        pd.DataFrame(examples).sort_values(["intended", "condition"], ascending=[False, True]),
    )
    save(SOURCE / "supp2_counts.csv", confusion)
    save(SOURCE / "supp3_items.csv", {task: np.sort(entropy(h[t])) for t, task in enumerate(ORDER)})
    save(SOURCE / "supp4_full.csv", pd.read_csv(OUTPUT / "alignment/summaries.csv"))
    save(SOURCE / "supp5_6_contrasts.csv", pd.read_csv(OUTPUT / "alignment/hypotheses.csv"))


def observer_accuracies():
    """Calculate the Fig. 2 dots locally from the OSF ratings."""
    _, _, people, _, target = inputs(individual=True)
    scores = {}
    for i, task in enumerate(ORDER):
        selected = people[i][:, np.arange(180), target].sum(1)
        scores[task] = np.sort(selected / people[i].sum((1, 2)))
    return pd.DataFrame(scores)


def ratings():
    save(SOURCE / "fig2_observers.csv", observer_accuracies())
    for origin, name in [
        ("release/recognition_by_condition", "observed"),
        ("human/h1_h3_predicted_accuracy", "fitted"),
        ("human/h1_h3_probability_contrasts", "contrasts"),
        ("human/h1_h3_hypothesis_tests", "tests"),
    ]:
        save(SOURCE / f"fig2_{name}.csv", pd.read_csv(OUTPUT / f"{origin}.csv"))
    splits = pd.read_csv(OUTPUT / "sensitivity/splits.csv")
    save(SOURCE / "fig3.csv", splits[splits.comparison.isin(ORDER)])
    save(SOURCE / "supp4_halves.csv", splits)
    effects = pd.read_csv(OUTPUT / "comparative/effects.csv")
    for number, contrasts in [(4, ["SD-D", "SV-V"]), (5, ["V-D", "SV-SD"])]:
        subset = effects[effects.contrast.isin(contrasts) & effects.metric.isin(["target", "top"])]
        save(SOURCE / f"fig{number}_shares.csv", subset)
    assisted = pd.read_csv(OUTPUT / "annotation/panels.csv").query(
        "metric=='Brier' and source==reference and weight=='3'"
    )
    save(SOURCE / "fig7_assisted.csv", assisted[assisted.model.isin(MODELS)])
    ambiguity = pd.read_csv(OUTPUT / "comparative/ambiguity.csv")
    save(SOURCE / "supp7_entropy.csv", ambiguity.query("metric=='entropy_rho'"))


def individual():
    h7 = pd.read_csv(OUTPUT / "human/h7_uncertainty_models.csv").query("is_primary").copy()
    for name, k in [("percent", 0), ("low", -1.96), ("high", 1.96)]:
        h7[name] = 100 * np.expm1(0.1 * (h7.estimate + k * h7.standard_error))
    save(SOURCE / "supp3_behavior.csv", h7)
    participants = release().participants
    measures = [
        *TIPI_TRAITS,
        "state_empathy_total",
        "alexithymia_total",
        "momentary_valence",
        "momentary_arousal",
    ]
    scales = participants[measures].agg(["mean", "std", "min", "max"]).T
    save(OUTPUT / "self_report_summary.csv", scales.rename_axis("measure").reset_index())
    save(
        OUTPUT / "audit/poles.csv",
        [
            {
                "condition": c,
                "trait": trait,
                "low": (g[trait] < 4).sum(),
                "neutral": (g[trait] == 4).sum(),
                "high": (g[trait] > 4).sum(),
            }
            for c, g in participants.groupby("condition")
            for trait in TIPI_TRAITS
        ],
    )
