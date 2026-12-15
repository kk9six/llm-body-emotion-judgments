"""Refit the human analyses using only the de-identified release for all primary models."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd

from analysis import hypothesis_4 as h4
from analysis import hypothesis_4_sum_to_zero as hz
from analysis import protocol_analysis_shared as ps
from analysis.hypothesis_1_2_3 import analyze_h1_h2_h3
from analysis.hypothesis_5 import analyze_h5
from analysis.hypothesis_5_followup import analyze_h5_extended
from analysis.hypothesis_6 import analyze_h6
from analysis.hypothesis_6_followup import analyze_h6_extended
from analysis.hypothesis_7 import analyze_h7

from . import EMOTIONS, TIPI_TRAITS, release, save


def factorial(data, root, diagnostics, *, adjusted=True):
    fit, tests = analyze_h1_h2_h3(data)
    for name, table in ps.factorial_result_tables(fit, tests).items():
        if "random_effects" not in name:
            save(root / name, table)
    model = fit.model
    diagnostics.append(ps.model_diagnostic_row("factorial", model))

    def interaction(b):
        return sum(
            4
            * c
            * v
            * ps._marginal_logistic_probability(
                b @ [1, c, v, c * v], model.participant_variance + model.item_variance
            )
            for c in (-0.5, 0.5)
            for v in (-0.5, 0.5)
        )

    delta = interaction(model.beta)
    grad = np.array(
        [
            (interaction(model.beta + x) - interaction(model.beta - x)) / 2e-5
            for x in np.eye(4) * 1e-5
        ]
    )
    se = np.sqrt(grad @ model.covariance @ grad)
    save(
        root / "interaction.csv",
        [{"estimate": delta, "se": se, "low": delta - 1.96 * se, "high": delta + 1.96 * se}],
    )
    if not adjusted:
        return
    sensitivity = []
    t = data.label_trials.query("condition!='scenario'")
    for omit in [None, *sorted(t.performer_id.unique())]:
        f = t[t.performer_id != omit]
        if omit is None:
            x = f.condition.map(ps.FACTORIAL_CONDITIONS)
            c, v = np.array(x.to_list()).T - 0.5
            cols = ["z_" + k for k in TIPI_TRAITS]
            m = ps.fit_crossed_glmm(
                f.correct,
                np.column_stack((np.ones(len(f)), c, v, c * v, f[cols])),
                [*model.names, *cols],
                f.participant_id,
                f.item_id,
                family="binomial",
            )
        else:
            m = ps.fit_factorial_accuracy(replace(data, label_trials=f)).model
        label = "TIPI adjustment" if omit is None else "omit " + omit
        diagnostics.append(ps.model_diagnostic_row(label, m))
        sensitivity.append(m.coefficient_table().assign(check=label))
    save(root / "factorial_sensitivity.csv", pd.concat(sensitivity))


def run(out):
    data = release()
    root = out / "human"
    diagnostics = []
    print("Factorial and sensitivity", flush=True)
    factorial(data, root, diagnostics)
    print("Moderation", flush=True)
    for label, fit_fn, ext in [
        ("h5", analyze_h5, analyze_h5_extended),
        ("h6", analyze_h6, analyze_h6_extended),
    ]:
        fit = fit_fn(data)
        diagnostics.extend(
            [
                ps.model_diagnostic_row(label + "_full", fit.full_model),
                ps.model_diagnostic_row(label + "_reduced", fit.reduced_model),
            ]
        )
        save(root / (label + "_test.csv"), fit.test)
        print("Follow-ups", label, flush=True)
        for name, table in ext(data, fit).tables.items():
            if "covariance" not in name:
                save(root / name, table)
    print("Uncertainty", flush=True)
    cond, _, labels, grids, tests, models = analyze_h7(data, 240000)
    save(root / "h7_uncertainty_models.csv", tests)
    save(root / "entropy.csv", cond.drop(columns="source_recognition_accuracy"))
    for key, m in models.items():
        diagnostics.append(ps.model_diagnostic_row(key, m))
        save(root / (key + ".csv"), m.coefficient_table())
    save(root / "diagnostics.csv", diagnostics)
    print("Trait contrasts", flush=True)
    for code, design in [
        ("reference", h4._make_h4_design),
        ("centered", hz._make_h4_sum_to_zero_design),
    ]:
        with patch.object(h4, "_make_h4_design", design):
            model, tests, val, vt, aro, at = h4.analyze_h4(data)
            for key, m in [("label", model), ("valence", val), ("arousal", aro)]:
                diagnostics.append(ps.model_diagnostic_row(code + "_" + key, m))
            for key, tab in [("multinomial", tests), ("valence", vt), ("arousal", at)]:
                save(root / code / f"h4_{key}_moderation.csv", tab)
            for key, tab in (
                h4.multinomial_followup_tables(model, list(EMOTIONS))
                | h4.multinomial_condition_effect_tables(model, list(EMOTIONS))
            ).items():
                if "distributions" in key or "probability_simple" in key:
                    save(root / code / key, tab)
    save(root / "diagnostics.csv", diagnostics)
    from .associations import extra

    extra(data, root, diagnostics, labels, grids, models)
