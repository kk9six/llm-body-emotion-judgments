"""Render the manuscript's seven vector figures from saved results."""

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb as mpl_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from analysis.paper import CONDITIONS, EMOTIONS, MODELS, RESULTS
from analysis.paper.alignment import ORDER
from analysis.paper.ratings import missing_inputs
from analysis.paper.source import observer_accuracies

from .style import (
    AGREEMENT_MAP,
    ANIMATION,
    BAND,
    CAP,
    CHOICE_MAP,
    CONDITION_COLORS,
    CONTEXT_CHANGE,
    DESCRIPTION,
    DIVIDER,
    GRID,
    INK,
    INTERVAL,
    MARK,
    MUTE,
    NO_SCENARIO,
    RESPONSES,
    SMALL,
    TITLE,
    WIDTH,
    WITH_SCENARIO,
    axes,
    canvas,
    heading,
    key,
    label,
    rule,
    zero_line,
)

MODELS12 = MODELS[:12]
FORMATS = ("Scenario", "Description", "Animation", "Scenario + description", "Scenario + animation")


SOURCE = RESULTS / "source_data"


def design(r, *, export, responses=RESPONSES, text_colors=(DESCRIPTION, ANIMATION), visual_count=5):
    """Draw the common experiment with a caller-selected palette and output destination."""
    fig = canvas(276)
    heading(fig, 2, 7, "a", "Five presentation conditions")
    label(fig, 368, 7, "5 performers × 12 intended emotions × 3 scenarios", ha="right", color=MUTE)
    rule(fig, 2, 368, 16, color=DIVIDER)
    label(fig, 2, 26, "Movement cue", bold=True)
    for x, title in [
        (129, "Without scenario"),
        (214, "With scenario"),
        (316, "Models per condition"),
    ]:
        label(fig, x, 26, title, ha="center", bold=True)
    rule(fig, 2, 368, 35)
    for j, (name, code, color, models) in enumerate(
        [
            ("Written description", "D", text_colors[0], 12),
            ("Animation", "V", text_colors[1], visual_count),
            ("No movement cue", "", MUTE, 12),
        ]
    ):
        y = 46 + j * 20
        label(fig, 2, y, name, color=color, bold=True)
        for x, c in ((129, code), (214, "S" + code)):
            label(fig, x, y, c or "—", ha="center", bold=True, color=color, size=8)
        label(fig, 316, y, str(models), ha="center")
        rule(fig, 2, 368, y + 10, color=DIVIDER if j == 2 else GRID)
    label(fig, 2, 108, "36 observers per condition", bold=True)
    label(fig, 190, 108, "One prediction per model and item", bold=True)
    label(fig, 2, 120, "One label and one valence–arousal rating per item")
    label(fig, 190, 120, "36 counts distributed across 12 labels")
    label(fig, 2, 138, "Model input → human group", bold=True)
    label(fig, 113, 138, "All five matched conditions, plus D → V and SD → SV")
    rule(fig, 2, 368, 150, color=DIVIDER)
    label(fig, 2, 163, "Shared scenario", bold=True)
    label(fig, 68, 163, "“Watch a baseball game.”")
    joy, sadness, other = responses
    for x, name, col in [
        (192, "Joy", joy),
        (233, "Sadness", sadness),
        (287, "Other labels", other),
    ]:
        fig.add_artist(
            Rectangle(
                (x / WIDTH, 1 - 166 / 276), 7 / WIDTH, 6 / 276, transform=fig.transFigure, fc=col
            )
        )
        label(fig, x + 10, 163, name, size=SMALL)
    # One illustrative pair already described in the stimulus section.
    pair = pd.read_csv(SOURCE / "supp1_examples.csv").rename(
        columns={"intended": "intended_emotion"}
    )
    for i, intended in enumerate(["joy", "sadness"]):
        t = pair.loc[pair.intended_emotion == intended].set_index("condition").loc[list(CONDITIONS)]
        assert len(t) == 5 and t[list(EMOTIONS)].sum(axis=1).eq(36).all()
        x = 2 + 188 * i
        heading(fig, x, 181, "bc"[i], "Performance intended to convey " + intended)
        ax = axes(fig, x + 17, 190, 159, 61)
        left = np.zeros(5)
        for counts, col in [(t.joy, joy), (t.sadness, sadness), (36 - t.joy - t.sadness, other)]:
            ax.barh(np.arange(5), counts, left=left, color=col, height=0.72, zorder=2)
            for j, v in enumerate(counts):
                if v:
                    ax.text(
                        left[j] + v / 2,
                        j,
                        str(v),
                        ha="center",
                        va="center",
                        color=cell_ink(mpl_rgb(col)),
                        size=6.0 if v == 1 else SMALL,
                    )
            left += counts.to_numpy()
        ax.set(
            yticks=range(5),
            yticklabels=ORDER,
            xticks=[0, 9, 18, 27, 36],
            ylim=(4.5, -0.5),
            xlim=(0, 36),
        )
        ax.grid(axis="x")
    label(fig, 185, 271, "Number of observers", ha="center", size=SMALL)
    export(fig, "design", r)


def effect_header(fig, top, *, right=367):
    for x, title in [(right - 54, "Estimate"), (right, "95% CI")]:
        label(fig, x, top, title, bold=True, ha="right", size=SMALL)


def effect(ax, row, mean, low, high):
    ax.errorbar(
        mean,
        row,
        xerr=[[mean - low], [high - mean]],
        fmt="o",
        ms=MARK,
        color=INK,
        capsize=CAP + 0.5,
        lw=INTERVAL,
        mew=0.75,
    )


def swarm(values, distance):
    """Place circles beside ties while retaining every measured coordinate in points."""
    offsets = np.zeros(len(values))
    active = []
    for i in np.argsort(values, kind="stable"):
        x = values[i]
        active = [(u, v) for u, v in active if x - u < distance]
        candidates = [0.0]
        for u, v in active:
            r = np.sqrt(distance**2 - (x - u) ** 2)
            candidates.extend([v + r, v - r])
        for y in sorted(candidates, key=abs):
            if all((x - u) ** 2 + (y - v) ** 2 >= distance**2 - 1e-8 for u, v in active):
                offsets[i] = y
                active.append((x, y))
                break
        else:
            raise ValueError("No space for a point")
    return offsets


def entropy_jitter(values, rng):
    """Separate nearby dots within each strip without moving their entropy values."""
    x = values * 183 / 1.02
    y = rng.uniform(-3.65, 3.65, (len(x), 32))
    result = np.zeros(len(x))
    for i, point in enumerate(x):
        # Reserve space for the mean marker. Pick the least crowded vertical
        # position in a small random sample. Dense clusters can still overlap.
        gap = np.hypot(point - x.mean(), y[i]) - 2.45
        near = np.flatnonzero(abs(x[:i] - point) < 2)
        if near.size:
            distances = np.hypot(point - x[near, None], y[i] - result[near, None])
            gap = np.minimum(gap, distances.min(axis=0))
        result[i] = y[i, np.argmax(np.minimum(gap, 1.85))]
    return result / 11


def human_figures(r, *, export, colors=CONDITION_COLORS, text_colors=None, show_p=False):
    if text_colors is None:
        text_colors = colors[1:3]
    observers = None if missing_inputs() else observer_accuracies()
    summary = pd.read_csv(r / "release/recognition_by_condition.csv").set_index("condition")
    pred = pd.read_csv(r / "human/h1_h3_predicted_accuracy.csv").set_index("condition")
    rng = np.random.default_rng(2804)
    fig = canvas(257)
    heading(fig, 2, 7, "a", "Observed accuracy")
    heading(fig, 195, 7, "b", "Fitted probability of recognition")
    if observers is None:
        print("Fig. 2a shows group estimates only. Extract the OSF ratings for observer dots.")
        key(fig, 33, 22, "D", INK, "Pooled accuracy")
    else:
        key(fig, 33, 22, "o", MUTE, "Observer (36 per group)")
        key(fig, 123, 22, "D", INK, "Pooled accuracy")
    key(fig, 226, 22, "o", colors[1], "Description")
    key(fig, 302, 22, "s", colors[2], "Animation")
    a = axes(fig, 32, 34, 148, 101)
    b = axes(fig, 225, 34, 141, 101)
    for j, c in enumerate(CONDITIONS):
        if observers is not None:
            g = observers[ORDER[j]]
            offsets = swarm(g.to_numpy() * 101 / 0.415, 2.55)
            offsets -= (offsets.max() + offsets.min()) / 2
            assert np.abs(offsets).max() < 8.8
            a.scatter(j - 0.125 + offsets / (148 / 5), g, s=2.3**2, alpha=0.88, c=colors[j], lw=0)
        row = summary.loc[c]
        a.errorbar(
            j + 0.325 if observers is not None else j,
            row.accuracy,
            yerr=[[row.accuracy - row.ci95_low], [row.ci95_high - row.accuracy]],
            fmt="D",
            mfc=INK,
            color=INK,
            ms=3.6,
            capsize=2.5,
            lw=INTERVAL,
        )
    a.set(
        xticks=range(5),
        xticklabels=ORDER,
        xlim=(-0.5, 4.5),
        xlabel="Presentation condition",
        ylabel="Intended label selected",
    )
    for i, marker in enumerate(("o", "s")):
        v = pred.loc[[CONDITIONS[1 + i], CONDITIONS[3 + i]]]
        y = v.predicted_accuracy
        b.errorbar(
            [0, 1],
            y,
            yerr=[y - v.ci95_low, v.ci95_high - y],
            color=colors[i + 1],
            marker=marker,
            lw=1.0,
            capsize=2.8,
        )
        for x, (val, code) in enumerate(zip(y, [ORDER[1 + i], ORDER[3 + i]])):
            b.text(
                x + (0.075 if x else -0.075),
                val,
                code,
                va="center",
                ha="left" if x else "right",
                color=text_colors[i],
                bbox={"fc": "white", "ec": "none", "pad": 0.55},
                weight="bold",
            )
    b.set(
        xlim=(-0.26, 1.26),
        xticks=[0, 1],
        xticklabels=["Absent", "Present"],
        xlabel="Scenario context",
    )
    for ax in a, b:
        ax.set(ylim=(0.1, 0.515), yticks=np.arange(0.1, 0.51, 0.1))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="y")
    heading(fig, 2, 174, "c", "Difference in estimated accuracy (percentage points)")
    # Leave room for the optional Wald tests while keeping the row labels fixed.
    left, right = 97, 367
    ci_right = right - 36 if show_p else right
    width = ci_right - 87 - left
    effect_header(fig, 174, right=ci_right)
    ax = axes(fig, left, 184, width, 53)
    if show_p:
        label(fig, right, 174, "P", bold=True, fontstyle="italic", ha="right", size=SMALL)
        tests = pd.read_csv(r / "human/h1_h3_hypothesis_tests.csv").set_index("term")
        terms = ["context", "visualized_motion", "context_x_visualized_motion"]
        p_values = tests.loc[terms, "p_value_two_sided"].to_numpy()
    contrasts = pd.read_csv(r / "human/h1_h3_probability_contrasts.csv").set_index("contrast")
    effects = contrasts.loc[
        ["average_context_probability_difference", "average_visual_probability_difference"],
        ["estimate", "ci95_low", "ci95_high"],
    ].to_numpy()
    interaction = pd.read_csv(r / "human/interaction.csv").loc[0, ["estimate", "low", "high"]]
    values = 100 * np.vstack([effects, interaction])
    for i, (v, lo, hi) in enumerate(values):
        effect(ax, i, v, lo, hi)
        ax.text(
            (ci_right - 54 - left) / width if show_p else 1.18,
            i,
            f"{v:+.2f}",
            ha="right",
            va="center",
            weight="bold",
            transform=ax.get_yaxis_transform(),
        )
        ax.text(
            (ci_right - left) / width if show_p else 1.475,
            i,
            f"[{lo:.2f}, {hi:.2f}]".replace("-", "−"),
            ha="right",
            va="center",
            transform=ax.get_yaxis_transform(),
        )
        if show_p:
            p = p_values[i]
            ax.text(
                (right - left) / width,
                i,
                "<0.001" if p < 0.001 else f"{p:.3f}",
                ha="right",
                va="center",
                transform=ax.get_yaxis_transform(),
            )
    zero_line(ax)
    ax.set(
        yticks=range(3),
        yticklabels=["Adding a scenario", "Animation vs description", "Interaction"],
        xticks=[-2, 0, 2, 4, 6, 8, 10, 12],
        xlim=(-2.2, 13),
        ylim=(2.5, -0.5),
    )
    ax.grid(axis="x")
    export(fig, "recognition", r)

    entropy = pd.read_csv(SOURCE / "supp3_items.csv")
    h7 = pd.read_csv(r / "human/h7_uncertainty_models.csv").query("is_primary").set_index("outcome")
    fig = canvas(152)
    heading(fig, 2, 7, "a", "Normalized entropy of label choices")
    key(fig, 186, 7, "o", MUTE, "Item", size=SMALL)
    key(fig, 227, 7, "D", INK, "Mean", hollow=True, size=SMALL)
    label(fig, 367, 7, "Mean entropy", bold=True, ha="right", size=SMALL)
    a = axes(fig, 97, 14, 183, 55)
    for i, c in enumerate(CONDITIONS):
        z = entropy[ORDER[i]]
        a.scatter(
            z,
            i + entropy_jitter(z.to_numpy(), rng),
            s=1.65**2,
            color=colors[i],
            lw=0,
            alpha=0.64,
        )
        a.plot(z.mean(), i, "D", mec=INK, mfc="white", ms=3.7, mew=0.8)
        a.text(
            1.475, i, f"{z.mean():.3f}", transform=a.get_yaxis_transform(), ha="right", va="center"
        )
    a.set(
        yticks=range(5),
        yticklabels=[f"{name} ({code})" for name, code in zip(FORMATS, ORDER, strict=True)],
        ylim=(4.5, -0.5),
        xlim=(-0.01, 1.01),
        xticks=np.arange(0, 1.01, 0.2),
    )
    heading(fig, 2, 91, "b", "Relative change per 0.10 increase in entropy")
    effect_header(fig, 91)
    b = axes(fig, 97, 99, 183, 37)
    for i, outcome in enumerate(
        ("answer_changes", "log_response_time_seconds", "extra_affective_grid_clicks")
    ):
        row = h7.loc[outcome]
        y, lo, hi = 100 * np.expm1(
            0.10 * (row.estimate + np.array([0, -1.96, 1.96]) * row.standard_error)
        )
        effect(b, i, y, lo, hi)
        for xpos, val, heavy in [
            (1.18, f"{y:+.1f}%", True),
            (1.475, f"[{lo:.1f}, {hi:.1f}]", False),
        ]:
            b.text(
                xpos,
                i,
                val.replace("-", "−"),
                transform=b.get_yaxis_transform(),
                va="center",
                ha="right",
                weight="bold" if heavy else "normal",
                size=SMALL,
            )
    b.set(
        yticks=range(3),
        yticklabels=["Answer changes", "Response time", "Extra grid clicks"],
        ylim=(2.5, -0.5),
        xlim=(-5, 15),
        xticks=[-5, 0, 5, 10, 15],
    )
    zero_line(b)
    b.xaxis.set_major_formatter(PercentFormatter(100, 0))
    for ax in a, b:
        ax.grid(axis="x")
    export(fig, "uncertainty", r)


def cell_ink(rgb):
    """Select readable text using relative luminance in linear sRGB."""
    x = np.asarray(rgb[:3])
    lum = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722]
    return "white" if lum < 0.18 else "black"


def heatmaps(r, *, export, cmap=AGREEMENT_MAP, limits=((0.13, 0.40), (0.26, 0.71))):
    tab = pd.read_csv(r / "alignment/summaries.csv")
    base = pd.read_csv(r / "sensitivity/splits.csv").query('model=="Human halves"')
    height = 246
    fig = canvas(height)
    keys = ["S", "D", "SD", "DV", "SDSV"]
    refs = ["S", "D", "SD", "V", "SV"]
    for j, (metric, title, lo, hi) in enumerate(
        [
            ("JSD", "JSD  (lower is closer)", *limits[0]),
            ("rho", "Spearman ρ  (higher is closer)", *limits[1]),
        ]
    ):
        left = 72 + 152 * j
        heading(fig, left, 7, "ab"[j], title)
        for x1, x2, t in [(0, 83, "Readers"), (88, 144, "Viewers")]:
            label(fig, left + (x1 + x2) / 2, 21, t, ha="center", bold=True)
            rule(fig, left + x1, left + x2, 27, color=DIVIDER)
        centers = [14, 42, 70, 102, 130]
        for pos, code, ref in zip(centers, ("S", "D", "SD", "D", "SD"), refs, strict=True):
            label(fig, left + pos, 34, code, ha="center", color=MUTE, size=SMALL)
            label(fig, left + pos, 45, ref, ha="center", bold=True)
        values = (
            tab[tab.metric == metric]
            .pivot(index="model", columns="comparison", values="estimate")
            .loc[list(MODELS12), keys]
            .to_numpy()
        )
        human = base[base.metric == metric].set_index("comparison").loc[refs, "mean"].to_numpy()
        for i, row in enumerate(np.vstack([values, human])):
            y = 58 + i * 12.9 + (3 if i >= 4 else 0) + (19 if i == 12 else 0)
            if j == 0:
                label(fig, 2, y, (*MODELS12, "Human halves")[i])
            for k, value in enumerate(row):
                x = left + centers[k]
                a = (value - lo) / (hi - lo)
                assert 0 <= a <= 1
                color = cmap(a if j else 1 - a)
                fig.add_artist(
                    Rectangle(
                        ((x - 13.65) / WIDTH, 1 - (y + 6.1) / height),
                        27.3 / WIDTH,
                        12.2 / height,
                        transform=fig.transFigure,
                        facecolor=color,
                        edgecolor="none",
                    )
                )
                label(
                    fig, x, y, f"{value:.3f}".removeprefix("0"), ha="center", color=cell_ink(color)
                )
        for i, s in enumerate(refs):
            label(fig, left + centers[i], 220, s, ha="center", bold=True, size=SMALL)
    label(fig, 2, 34, "Model input", size=SMALL, color=MUTE)
    label(fig, 2, 45, "Human group", bold=True)
    rule(fig, 2, 368, 212, color=DIVIDER)
    label(fig, 2, 220, "Within group", bold=True, size=SMALL)
    export(fig, "alignment", r)


# Symbols encode the comparison, independently of motion format and effect sign.
def comparison_symbols(alone, combined, change):
    symbols = {"H2a": ("o", alone), "H2b": ("s", combined), "H3": ("^", change)}
    symbols.update(Visual=symbols["H2a"], Visual_S=symbols["H2b"])
    return symbols


SYMBOLS = comparison_symbols(NO_SCENARIO, WITH_SCENARIO, CONTEXT_CHANGE)
METRICS = [("JSD", "JSD reduction"), ("rho", "Increase in Spearman ρ")]


def comparison_key(fig, x, top, code, title, symbols=SYMBOLS):
    marker, color = symbols[code]
    key(fig, x, top, marker, color, title, hollow=marker == "o", size=SMALL)


def interval_panel(ax, df, names, metric, keys, limits, ticks, labels, symbols=SYMBOLS):
    if len(names) > 5:
        ax.axhline(3.5, lw=0.55, color=DIVIDER)
    for g in range(0, len(names), 2):
        ax.axhspan(g - 0.5, g + 0.5, facecolor=BAND, lw=0, zorder=-1)
    zero_line(ax)
    offsets = [-0.21, 0.21] if len(keys) == 2 else [0]
    for offset, code in zip(offsets, keys, strict=True):
        v = df[(df.metric == metric) & (df.hypothesis == code)].set_index("model").loc[list(names)]
        assert v.low.min() > limits[0] and v.high.max() < limits[1]
        marker, color = symbols[code]
        y = np.arange(len(names)) + offset
        ax.errorbar(
            v.estimate,
            y,
            xerr=[v.estimate - v.low, v.high - v.estimate],
            fmt=marker,
            ms=MARK,
            mfc="white" if marker == "o" else color,
            color=color,
            lw=INTERVAL,
            mew=0.82 if marker == "o" else 0.6,
            capsize=CAP,
        )
        if len(names) in (3, 5):
            for pos, value in zip(y, v.estimate, strict=True):
                ax.text(
                    1.24,
                    pos,
                    f"{value:+.3f}".replace("-", "−"),
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    size=SMALL,
                    color=color,
                )
    ax.set(
        yticks=range(len(names)),
        yticklabels=names if labels else [],
        ylim=(len(names) - 0.5, -0.5),
        xticks=ticks,
        xlim=limits,
    )
    ax.set_xticklabels(["0" if v == 0 else f"{v:.2f}".replace("-", "−") for v in ticks])
    ax.grid(axis="x")


def comparison_row(fig, df, top, height, names, keys, scales, directions, letters, symbols=SYMBOLS):
    # Keep zero at the same horizontal fraction in both metrics of a row.
    fractions = [(-lo / (hi - lo)) for (lo, hi), _ in scales]
    assert np.isclose(*fractions)
    for j, (metric, title) in enumerate(METRICS):
        x = 72 + 155 * j
        heading(fig, x, top - 10, letters[j], title)
        width = 113 if len(names) in (3, 5) else 140
        if len(names) in (3, 5):
            label(fig, x + 140, top - 10, "Estimate", ha="right", size=SMALL, bold=True)
        ax = axes(fig, x, top, width, height)
        interval_panel(ax, df, names, metric, keys, *scales[j], labels=j == 0, symbols=symbols)
        label(fig, x, top + height + 21, directions[0], size=SMALL, color=MUTE)
        label(fig, x + width, top + height + 21, directions[1], ha="right", size=SMALL, color=MUTE)


def contrast_plots(r, *, export, symbols=SYMBOLS, visual_models):
    df = pd.read_csv(r / "alignment/hypotheses.csv")
    fig = canvas(388)
    label(fig, 2, 7, "Same text prediction, different groups", bold=True, size=TITLE)
    comparison_key(fig, 155, 7, "H2a", "H2a   No scenario (D vs V)", symbols)
    comparison_key(fig, 255, 7, "H2b", "H2b   With scenario (SD vs SV)", symbols)
    rule(fig, 2, 367, 15)
    label(fig, 2, 24, "Reader advantage", bold=True, size=SMALL)
    comparison_row(
        fig,
        df,
        34,
        151,
        MODELS12,
        ["H2a", "H2b"],
        [
            ((-0.05, 0.17), [-0.05, 0, 0.05, 0.10, 0.15]),
            ((-0.08, 0.272), [-0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25]),
        ],
        ("Favors viewers", "Favors readers"),
        "ab",
        symbols=symbols,
    )
    label(fig, 2, 223, "Scenario added for model and readers", bold=True, size=TITLE)
    comparison_key(
        fig, 155, 223, "H3", "H3   Scenario + description (SD) vs description alone (D)", symbols
    )
    rule(fig, 2, 367, 231)
    label(fig, 2, 240, "Context effect", bold=True, size=SMALL)
    comparison_row(
        fig,
        df,
        250,
        111,
        MODELS12,
        ["H3"],
        [
            ((-0.08, 0.04), [-0.06, -0.03, 0, 0.03]),
            ((-0.14, 0.07), [-0.10, -0.05, 0, 0.05]),
        ],
        ("Favors D", "Favors SD"),
        "cd",
        symbols=symbols,
    )
    export(fig, "contrasts", r)

    visual_height = round(64 * len(visual_models) / 3)
    scales = [
        ((-0.08, 0.08), [-0.06, -0.03, 0, 0.03, 0.06]),
        ((-0.12, 0.12), [-0.10, -0.05, 0, 0.05, 0.10]),
    ]
    if len(visual_models) > 3:
        scales = [((-0.19, 0.125), [-0.15, -0.1, -0.05, 0, 0.05, 0.10])] * 2
    fig = canvas(61 + visual_height)
    label(fig, 2, 7, "Same viewers, different model inputs", bold=True, size=TITLE)
    comparison_key(fig, 155, 7, "Visual", "No scenario (V vs D)", symbols)
    comparison_key(fig, 255, 7, "Visual_S", "With scenario (SV vs SD)", symbols)
    rule(fig, 2, 367, 15)
    label(fig, 2, 24, "Model", bold=True, size=SMALL)
    comparison_row(
        fig,
        df,
        34,
        visual_height,
        visual_models,
        ["Visual", "Visual_S"],
        scales,
        ("Favors text", "Favors visual input"),
        "ab",
        symbols=symbols,
    )
    export(fig, "visual_input", r)


def supplement(r, *, export, cmap=CHOICE_MAP, cell_edges="none"):
    lab = pd.read_csv(SOURCE / "supp2_counts.csv")
    fig = canvas(395)
    short = [s[:3].title() for s in EMOTIONS]
    assert len(set(short)) == len(EMOTIONS)
    # Pair the same movement information across the two context levels.
    for i, (index, slot) in enumerate([(0, 0), (1, 2), (3, 3), (2, 4), (4, 5)]):
        x = 2 + 186 * (slot % 2)
        top = 7 + 131 * (slot // 2)
        heading(fig, x, top, "abcde"[i], f"{FORMATS[index]} ({ORDER[index]})")
        f = lab[lab.task == ORDER[index]].set_index("intended").loc[list(EMOTIONS), list(EMOTIONS)]
        cm = f.div(f.sum(axis=1), axis=0)
        assert cm.to_numpy().max() <= 0.8
        ax = axes(fig, x + 18, top + 19, 158, 101)
        im = ax.pcolormesh(
            np.arange(13) - 0.5,
            np.arange(13) - 0.5,
            cm,
            cmap=cmap,
            vmin=0,
            vmax=0.8,
            edgecolors=cell_edges,
            linewidth=0.4 if cell_edges != "none" else 0,
        )
        ax.invert_yaxis()
        for k, l in zip(*np.where((cm.to_numpy() >= 0.20) | np.eye(12, dtype=bool)), strict=True):
            val = cm.iloc[k, l]
            ax.text(
                l,
                k,
                f"{100 * val:.0f}",
                ha="center",
                va="center",
                size=6.1,
                color=cell_ink(im.cmap(im.norm(val))),
                weight="bold" if k == l else "normal",
            )
        ax.set_xticks(range(12), short, size=6.1)
        ax.set_yticks(range(12), short, size=6.1)
        ax.xaxis.tick_top()
        ax.tick_params(axis="both", length=0, pad=2)
        ax.spines.bottom.set_visible(False)
    label(fig, 191, 7, "Rows", bold=True)
    label(fig, 214, 7, "Intended label")
    label(fig, 272, 7, "Columns", bold=True)
    label(fig, 305, 7, "Selected label")
    rule(fig, 191, 366, 15)
    for i, (s, name) in enumerate(zip(short, EMOTIONS)):
        x = 191 + 85 * (i // 6)
        y = 24 + (i % 6) * 10.2
        label(fig, x, y, s, bold=True, size=SMALL)
        label(fig, x + 18, y, name.title(), size=SMALL)
    label(fig, 191, 92, "Responses per row (%)", bold=True)
    scale = fig.colorbar(
        im,
        cax=axes(fig, 197, 102, 159, 9),
        orientation="horizontal",
        ticks=np.arange(0, 0.81, 0.2),
        format=PercentFormatter(1, 0),
    )
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")
    scale.outline.set_visible(False)
    export(fig, "confusions", r)
