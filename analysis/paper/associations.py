"""Additional associations and checks on uncertainty in the archived analyses."""

import numpy as np
import pandas as pd
from scipy import special, stats

from analysis import hypothesis_4 as h4
from analysis import hypothesis_4_sum_to_zero as hz
from analysis import hypothesis_7 as h7
from analysis import protocol_analysis_shared as ps

from . import CONDITIONS, EMOTIONS, STIM, TIPI_TRAITS, save

SELECTED = [*EMOTIONS[1:], EMOTIONS[0]]


def multinomial_check(f, root):
    # Evaluate the same 44-df contrasts before clipping, and under participant clustering.
    x, names, ix = hz._make_h4_sum_to_zero_design(f, EMOTIONS)
    m = ps.fit_clustered_multinomial(f, x, names, "selected_emotion", SELECTED)
    z, nn, _ = h4._make_h4_design(f, EMOTIONS)
    alt = ps.fit_clustered_multinomial(f, z, nn, "selected_emotion", SELECTED)

    def prob(logits):
        return special.softmax(np.c_[logits, np.zeros(len(f))], axis=1)

    p = prob(x @ m.beta)
    diff = np.abs(p - prob(z @ alt.beta)).max()
    # Work on unique covariate rows for the expected information matrix.
    ids, indices, counts = np.unique(x, axis=0, return_index=True, return_counts=True)
    pr = p[indices, :-1]
    weights = (np.eye(11) * pr[:, :, None] - pr[:, :, None] * pr[:, None, :]) * counts[
        :, None, None
    ]
    bread = np.linalg.inv(
        np.einsum("gi,gj,gab->iajb", ids, ids, weights, optimize=True).reshape(451, 451)
    )
    residual = (
        np.eye(12)[pd.Categorical(f.selected_emotion, categories=SELECTED).codes][:, :-1]
        - p[:, :-1]
    )
    scores = (x[:, :, None] * residual[:, None, :]).reshape(len(f), -1)

    def meat(values):
        codes, levels = pd.factorize(values)
        summed = np.zeros((len(levels), scores.shape[1]))
        np.add.at(summed, codes, scores)
        return (summed.T @ summed) * len(levels) / (len(levels) - 1)

    participant = meat(f.participant_id)
    both = participant + meat(f.item_id) - (scores.T @ scores) * len(f) / (len(f) - 1)
    rows = []
    for label, matrix in [("participant", participant), ("two_way", both)]:
        cov = bread @ matrix @ bread * (len(f) - 1) / (len(f) - scores.shape[1])
        eig = np.linalg.eigvalsh(cov)
        for trait, cols in ix.items():
            idx = (11 * np.array(cols)[:, None] + np.arange(11)).ravel()
            sub = cov[np.ix_(idx, idx)]
            ev = np.linalg.eigvalsh(sub)
            stat, df, pval = ps._wald_test(m.beta.ravel(), cov, idx)
            rows.append(
                {
                    "trait": trait,
                    "method": label,
                    "max_probability_discrepancy": diff,
                    "score_max": abs(scores.sum(axis=0)).max(),
                    "negative_full": (eig < -1e-9).sum(),
                    "negative_block": (ev < -1e-9).sum(),
                    "min_eigenvalue": ev.min(),
                    "df": df,
                    "statistic": stat if ev.min() > 0 else np.nan,
                    "p": pval if ev.min() > 0 else np.nan,
                }
            )
    checks = pd.DataFrame(rows)
    checks["q"] = checks.groupby("method").p.transform(
        lambda s: ps._bh_adjust(s) if s.notna().all() else np.nan
    )
    save(root / "covariance_check.csv", checks)


def associations(data, root, diag):
    rows = []
    for subset in [
        TIPI_TRAITS,
        ("state_empathy_total",),
        ("alexithymia_total",),
        ("momentary_valence", "momentary_arousal"),
    ]:
        section = "baseline" if subset[0].startswith("momentary") else "traits"
        for y in ["correct", "selected_emotion", "valence", "arousal"]:
            f = data.label_trials if y in ("correct", "selected_emotion") else data.grid_trials
            base, names, _ = hz._make_h4_sum_to_zero_design(f, EMOTIONS)
            terms = ["z_" + t for t in subset]
            names = names[:16] + terms
            x = np.column_stack((base[:, :16], f[terms]))
            assert np.linalg.matrix_rank(x) == len(names)
            if y == "selected_emotion":
                fit = ps.fit_clustered_multinomial(f, x, names, y, SELECTED)
            else:
                args = (f[y], x, names, f.participant_id, f.item_id)
                fit = (
                    ps.fit_crossed_glmm(*args, family="binomial")
                    if y == "correct"
                    else ps.fit_crossed_lmm(*args, reml=True)
                )
            diag.append(ps.model_diagnostic_row("association_" + y + "_" + terms[0], fit))
            for j, t in enumerate(subset, 16):
                row = {"section": section, "trait": t, "outcome": y, "n": len(f)}
                if y == "selected_emotion":
                    w, df, p = ps._wald_test(
                        fit.beta.ravel(), fit.covariance, range(j * 11, (j + 1) * 11)
                    )
                    row.update(stat=w, df=df, p=p)
                else:
                    b, se = fit.beta[j], np.sqrt(fit.covariance[j, j])
                    row.update(
                        estimate=b,
                        se=se,
                        low=b - 1.96 * se,
                        high=b + 1.96 * se,
                        stat=b / se,
                        df=1,
                        p=2 * stats.norm.sf(abs(b / se)),
                    )
                rows.append(row)
    tab = pd.DataFrame(rows)
    tab["q"] = tab.groupby(["section", "outcome"]).p.transform(ps._bh_adjust)
    save(root / "associations.csv", tab)


def extra(data, root, diagnostics, labels, grids, models):
    multinomial_check(labels, root)
    associations(data, root, diagnostics)
    # Label-first response includes prior exposure. Check duration and second responses.
    dur = pd.read_csv(STIM, dtype={"stimulus_id": str}).set_index("stimulus_id").duration_seconds
    rt = labels[labels.rt_ms.between(1, 240000)].copy()
    rows = []
    for key, f in [("adjust_duration", rt), ("second_only", rt[rt.response_mode_index == 1])]:
        x, names = h7._make_h7_design(f, "ambiguity_entropy_condition_loo")
        if key == "second_only":
            x, names = x[:, :-1], names[:-1]
        else:
            exposure = (
                f.trial_id.map(dur)
                * f.condition.isin([CONDITIONS[2], CONDITIONS[4]])
                * (1 - f.response_mode_index)
            )
            x, names = np.column_stack((x, exposure)), names + ["exposure"]
        m = ps.fit_crossed_lmm(
            np.log(f.rt_ms / 1000), x, names, f.participant_id, f.item_id, reml=True
        )
        rows.append(m.coefficient_table().iloc[[1]].assign(specification=key, n=len(f)))
        diagnostics.append(ps.model_diagnostic_row(key, m))
    save(root / "timing_sensitivity.csv", pd.concat(rows))
    residuals = []
    for name, y, f in [
        ("answer_changes", "answer_changes", labels),
        ("extra_grid_clicks", "extra_grid_clicks", grids),
    ]:
        m = models["condition_specific_" + name]
        x, _ = h7._make_h7_design(f, "ambiguity_entropy_condition_loo")
        mu = np.exp(
            x @ m.beta
            + f.participant_id.map(dict(zip(m.participant_levels, m.participant_effects)))
            + f.item_id.map(dict(zip(m.item_levels, m.item_effects)))
        )
        residuals.append(
            {
                "outcome": name,
                "pearson_mean_square": (((f[y] - mu) ** 2) / (mu + m.dispersion * mu**2)).mean(),
                "observed_zero": (f[y] == 0).mean(),
                "predicted_zero": ((1 + m.dispersion * mu) ** (-1 / m.dispersion)).mean(),
            }
        )
    save(root / "count_diagnostics.csv", residuals)
    save(root / "diagnostics.csv", diagnostics)
