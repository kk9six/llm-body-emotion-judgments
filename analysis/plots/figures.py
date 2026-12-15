"""Render the article displays from the numerical source tables."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.textpath import TextToPath

from ..paper import EMOTIONS, INPUT, OUTPUT, RESULTS
from ..paper.alignment import ORDER
from ..paper.study import MODELS, VISUAL_MODELS
from . import palette as pal
from . import shared
from .paired_accuracy import paired_accuracy_figure
from .style import (
    INK,
    MUTE,
    TITLE,
    axes,
    canvas,
    heading,
    key,
    label,
    rule,
    save_pub_set,
    zero_line,
)

HUMAN = RESULTS / "supplementary_data_1"
SAVED = RESULTS / "supplementary_data_2"
OUT = RESULTS / "supplementary_data_3"

# Sample positions in the archived 4 Hz sequence, counting from zero.
FRAME_INDICES = (0, 8, 14, 21, 26, 33, 42)

src = RESULTS / "source_data"
names = ["Human halves", *MODELS]


def agreement_key(fig):
    """Use the spare corner above the row labels for the two metrics' shared key."""
    label(fig, 2, 7, "Weaker", size=6.5)
    label(fig, 64, 7, "Stronger", size=6.5, ha="right")
    ax = axes(fig, 2, 14, 62, 5)
    ax.pcolormesh(
        np.linspace(0, 1, 128)[None, :], cmap=pal.AGREEMENT, edgecolors="face", linewidth=0.2
    )
    ax.axis("off")


def export(fig, name, *, section="main"):
    try:
        if name in ("agreement", "alignment"):
            agreement_key(fig)
        if name == "visual_input":
            # Use the darker tones for the small printed estimates beside the intervals.
            text_colors = {pal.BLUE_LINE: pal.BLUE_INK, pal.ROSE_LINE: pal.ROSE_INK}
            for ax in fig.axes:
                for estimate in ax.texts:
                    estimate.set_color(text_colors[estimate.get_color()])
        save_pub_set(fig, OUTPUT / "figures" / section, name)
    finally:
        plt.close(fig)


def shared_figures():
    """Use a common palette and label style for both sets of figures."""

    def publish(fig, name, _results):
        if name == "recognition":
            headings = {
                "Observed accuracy": "Observed human recognition accuracy",
                "Fitted probability of recognition": "Estimated human recognition accuracy",
                "Difference in estimated accuracy (percentage points)": (
                    "Estimated effects on human accuracy (percentage points)"
                ),
            }
            for text in fig.texts:
                if text.get_text() in headings:
                    text.set_text(headings[text.get_text()])
            fig.axes[0].set_ylabel("Matches to intended emotion")
        export(fig, name, section="main" if name == "recognition" else "supplementary")

    text_colors = (pal.BLUE_INK, pal.ROSE_INK)
    shared.design(
        HUMAN,
        export=publish,
        responses=(pal.JOY, pal.SADNESS, pal.OTHER),
        text_colors=text_colors,
        visual_count=len(VISUAL_MODELS),
    )
    shared.human_figures(
        HUMAN,
        export=publish,
        colors=(MUTE, pal.BLUE, pal.ROSE, pal.BLUE, pal.ROSE),
        text_colors=text_colors,
        show_p=True,
    )
    shared.supplement(HUMAN, export=publish, cmap=pal.FREQUENCY, cell_edges="white")
    shared.heatmaps(SAVED, export=publish, cmap=pal.AGREEMENT, limits=pal.LIMITS)
    symbols = shared.comparison_symbols(pal.BLUE_LINE, pal.ROSE_LINE, pal.BLUE_INK)
    shared.contrast_plots(SAVED, export=publish, symbols=symbols, visual_models=VISUAL_MODELS)


def avatar_frames():
    for j in FRAME_INDICES:
        frame = plt.imread(INPUT / "frames" / f"{j + 1:02d}.png")
        assert frame.shape[:2] == (342, 850)
        yield j / 4, frame


def overview():
    fig = canvas(321)
    heading(fig, 2, 7, "a", "Stimuli for one performance")
    label(fig, 368, 7, "Intended emotion   Sadness", ha="right", color=MUTE, bold=True)
    left = 80
    width = 39
    height = width * 308 / 224
    label(fig, 2, 15 + height / 2, "Visualized motion", bold=True)
    if not (INPUT / "frames").is_dir():
        label(fig, 224, 44, "Avatar frames excluded from the data release", ha="center", color=MUTE)
        print("Fig. 1a omits the seven avatar frames.")
        frames = ()
    else:
        frames = avatar_frames()
    for i, (_, frame) in enumerate(frames):
        # The same viewing window for all poses preserves the fixed camera and body scale.
        ax = axes(fig, left + (width + 2.5) * i, 15, width, height)
        ax.imshow(frame, interpolation="none", extent=(0, 850, 342, 0))
        ax.set(xlim=(318, 542), ylim=(318, 10))
        ax.axis("off")
    if frames:
        # A single arrow indicates playback order. The selected frames are not equally spaced in time.
        track = axes(fig, left, 71, 368 - left, 12)
        track.axis("off")
        track.add_patch(
            FancyArrowPatch(
                (0, 0.5),
                (1, 0.5),
                transform=track.transAxes,
                arrowstyle="-|>",
                mutation_scale=7,
                linewidth=0.8,
                shrinkA=0,
                shrinkB=0,
                color=pal.BLUE_INK,
            )
        )
        track.text(
            0.5,
            0.5,
            "Continuous playback",
            transform=track.transAxes,
            ha="center",
            va="center",
            color=pal.BLUE_INK,
            size=6.6,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 3},
        )
    for i, (term, desc) in enumerate(
        [
            ("Scenario", "Watch a baseball game."),
            (
                "Motion description",
                "The person brings both hands to the head, squats and shakes the head.",
            ),
        ]
    ):
        label(fig, 2, 97 + 12 * i, term, bold=True)
        label(fig, left, 97 + 12 * i, desc)
    rule(fig, 2, 368, 121)
    heading(fig, 2, 133, "b", "Five presentation conditions")
    for y, task, info, n in [
        (148, "S", "Scenario alone", 12),
        (160, "D", "Motion description", 12),
        (172, "V", "Visualized motion", len(VISUAL_MODELS)),
        (184, "SD", "Scenario and motion description", 12),
        (196, "SV", "Scenario and visualized motion", len(VISUAL_MODELS)),
    ]:
        label(fig, 3, y, task, bold=True)
        label(fig, 25, y, info)
        label(fig, 153, y, "36 observers")
        label(fig, 231, y, str(n) + " models")
        label(fig, 368, y, "180 performances", ha="right", color=MUTE)
    rule(fig, 2, 368, 208)
    heading(fig, 2, 220, "c", "Observed and predicted choices for this performance")
    example = pd.read_csv(src / "fig1.csv")
    for q, (group, count_label) in enumerate(
        [
            ("Human observers", "36 per condition"),
            ("GPT-6.2 Astra", "36 simulated choices per condition"),
        ]
    ):
        rows = example[example.group == group].set_index("task")
        x = 3 + 189 * q
        label(fig, x, 234, f"{group} ({count_label})", bold=True)
        ax = axes(fig, x + 14, 241, 161, 62)
        for j, task in enumerate(ORDER):
            counts = rows.loc[task, list(EMOTIONS)].to_numpy()
            a, b = counts[9], counts[7]
            start = 0
            for value, col in zip([a, b, 36 - a - b], [pal.SADNESS, pal.JOY, pal.OTHER]):
                ax.barh(j, value, left=start, height=0.76, color=col)
                if value:
                    ax.text(
                        start + value / 2,
                        j,
                        str(value),
                        ha="center",
                        va="center",
                        color=INK,
                        size=6.1,
                    )
                start += value
        ax.set(xlim=(0, 36), ylim=(4.5, -0.5), yticks=range(5), yticklabels=ORDER, xticks=[])
        ax.spines["bottom"].set_visible(False)
    for x, t, col in zip(
        [82, 155, 203], ["Sadness", "Joy", "Other ten choices"], [pal.SADNESS, pal.JOY, pal.OTHER]
    ):
        key(fig, x, 314, "s", col, t)
    export(fig, "overview")


def agreement():
    d = pd.read_csv(SAVED / "sensitivity/splits.csv")
    d = d[d.comparison.isin(ORDER)]
    fig = canvas(250)
    for j, (metric, title, lo, hi) in enumerate(
        [
            ("JSD", "JSD    lower is closer", *pal.LIMITS[0]),
            ("rho", "Rank    higher is closer", *pal.LIMITS[1]),
        ]
    ):
        x = 81 + j * 149
        heading(fig, x, 7, "ab"[j], title)
        arr = (
            d[d.metric == metric]
            .pivot(index="model", columns="comparison", values="mean")
            .reindex(index=names, columns=ORDER)
            .values
        )
        assert lo <= np.nanmin(arr) and np.nanmax(arr) <= hi
        ax = axes(fig, x, 34, 138, 208)
        for i, a in enumerate(arr):
            for c, v in enumerate(a):
                f = (v - lo) / (hi - lo)
                if j == 0:
                    f = 1 - f
                col = "white" if np.isnan(v) else pal.AGREEMENT(f)
                ax.add_patch(
                    Rectangle(
                        (c - 0.485, i - 0.475),
                        0.97,
                        0.95,
                        facecolor=col,
                        edgecolor="none",
                    )
                )
                ax.text(
                    c,
                    i,
                    "–" if np.isnan(v) else f"{v:.3f}".lstrip("0"),
                    ha="center",
                    va="center",
                    size=6.8,
                    color=INK,
                )
        ax.set(xlim=(-0.5, 4.5), ylim=(12.5, -0.5), xticks=[], yticks=[])
        ax.axis("off")
        for c, t in enumerate(ORDER):
            label(fig, x + (c + 0.5) * 138 / 5, 25, t, bold=True, ha="center")
    for i, name in enumerate(names):
        label(fig, 2, 42 + i * 16, name, bold=i == 0)
    for i in [0, 5]:
        rule(fig, 2, 368, 34 + 16 * i)
    export(fig, "agreement")


def dot(ax, y, v, l, h, color, marker="o"):
    ax.plot([l, h], [y, y], color=color, lw=1, solid_capstyle="round")
    ax.plot(
        v,
        y,
        marker,
        color=color,
        ms=3.4,
        mec=color,
        mfc={pal.BLUE_LINE: pal.BLUE, pal.ROSE_LINE: pal.ROSE}.get(color, color),
        mew=0.7,
    )
    assert ax.get_xlim()[0] <= l <= v <= h <= ax.get_xlim()[1], (l, v, h, ax.get_xlim())


def prepare(ax, ticks, lim, rows):
    ax.set(ylim=(rows - 0.5, -0.5), yticks=[], xticks=ticks, xlim=lim)
    ax.grid(axis="x")
    zero_line(ax)


def transition_key(fig, x, marker, color, start, end):
    """Center the arrow on the capitals, keeping all three parts editable."""
    font = FontProperties(size=TITLE)
    metrics = TextToPath()

    def midpoint(text):
        _, height, descent = metrics.get_text_width_height_descent(text, font, ismath=False)
        return height / 2 - descent

    left = x + 7  # Text inset used by key().
    arrow_x = left + metrics.get_text_width_height_descent(start + " ", font, ismath=False)[0]
    end_x = left + metrics.get_text_width_height_descent(start + " → ", font, ismath=False)[0]
    key(fig, x, 7, marker, color, start, size=TITLE)
    label(fig, arrow_x, 7 - midpoint(start) + midpoint("→"), "→", size=TITLE)
    label(fig, end_x, 7, end, size=TITLE)


def change_panels(fig, changes, order, human_label, contrasts, scales):
    """Use the same layout and signs for the context and motion format comparisons."""
    jsd = changes.set_index(["model", "contrast"])
    shares = pd.read_csv(OUT / "effects.csv").set_index(["model", "contrast", "metric"])
    rule(fig, 2, 368, 15)
    nrows = len(order) + 1
    for i, name in enumerate([human_label, *order]):
        label(fig, 2, 54 + 15 * i, name, bold=i == 0)
    panels = [
        ("JSD", "Change in JSD"),
        ("top", "Change in votes for the\nmost frequent label (%)"),
        ("target", "Change in votes for the\nintended emotion (%)"),
    ]
    for j, (field, title) in enumerate(panels):
        ticks, lim = scales[field]
        # Leave extra room between the two vote headings.
        x = [81, 173, 277][j]
        first, _, second = title.partition("\n")
        heading(fig, x - 6, 24, "abc"[j], first)
        if second:
            label(fig, x + 5, 34, second, size=TITLE, bold=True)
        ax = axes(fig, x, 46.5, 84, 15 * nrows)
        prepare(ax, ticks, lim, nrows)
        if field == "JSD":
            ax.set_xticklabels(
                [f"{t:.2f}".replace("-0.", "−.").replace("0.", ".") if t else "0" for t in ticks]
            )
            ax.text(
                0,
                0,
                "—",
                ha="center",
                va="center",
                color=MUTE,
                bbox={"fc": "white", "ec": "none", "pad": 0.4},
            )
        for i, model in enumerate(order, 1):
            for contrast, offset, color, marker in [
                (contrasts[0], -3, pal.BLUE_LINE, "o"),
                (contrasts[1], 3, pal.ROSE_LINE, "s"),
            ]:
                if model not in VISUAL_MODELS:
                    if contrast == contrasts[1]:
                        continue
                    offset = 0
                if field == "JSD":
                    r = jsd.loc[(model, contrast), :]
                    dot(ax, i + offset / 15, r.estimate, r.low, r.high, color, marker)
                else:
                    r = shares.loc[(model, contrast, field), :]
                    dot(
                        ax,
                        i + offset / 15,
                        100 * r.prediction,
                        100 * r.prediction_low,
                        100 * r.prediction_high,
                        color,
                        marker,
                    )
                    if i == 1:
                        dot(
                            ax,
                            offset / 15,
                            100 * r.human,
                            100 * r.human_low,
                            100 * r.human_high,
                            color,
                            marker,
                        )
    rule(fig, 2, 368, 61.5)
    if len(order) > len(VISUAL_MODELS):
        rule(fig, 2, 368, 61.5 + len(VISUAL_MODELS) * 15)


def context():
    order = [*VISUAL_MODELS, *(m for m in MODELS if m not in VISUAL_MODELS)]
    fig = canvas(86 + 15 * len(order))
    changes = pd.read_csv(src / "fig4_divergence.csv")
    label(fig, 2, 7, "Adding a scenario", bold=True, size=TITLE)
    transition_key(fig, 118, "o", pal.BLUE_LINE, "D", "SD (description)")
    transition_key(fig, 247, "s", pal.ROSE_LINE, "V", "SV (animation)")
    scales = {
        "JSD": ([-0.1, -0.05, 0, 0.05], (-0.116, 0.09)),
        "top": ([-4, 0, 4, 8], (-6, 10)),
        "target": ([0, 4, 8, 12], (-2, 13)),
    }
    change_panels(fig, changes, order, "Human groups", ("SD-D", "SV-V"), scales)
    export(fig, "context")


def visual():
    fig = canvas(86 + 15 * len(VISUAL_MODELS))
    changes = pd.read_csv(src / "fig5_divergence.csv")
    label(fig, 2, 7, "Switching to animation", bold=True, size=TITLE)
    transition_key(fig, 118, "o", pal.BLUE_LINE, "D", "V (no scenario)")
    transition_key(fig, 247, "s", pal.ROSE_LINE, "SD", "SV (with scenario)")
    scales = {
        "JSD": ([0, 0.1, 0.2, 0.3], (-0.02, 0.31)),
        "top": ([-4, 0, 4, 8, 12], (-5.5, 14)),
        "target": ([-10, -5, 0, 5, 10, 15], (-12.5, 17.5)),
    }
    change_panels(fig, changes, VISUAL_MODELS, "Human observers", ("V-D", "SV-SD"), scales)
    export(fig, "visual")


def condition_rows(fig, scores, *, ticks, limits, human=False):
    """One row per source, with the same four condition symbols in both figures."""
    symbols = [
        ("D", "Description", pal.BLUE, pal.BLUE_LINE, "o"),
        ("SD", "Scenario + description", pal.BLUE, pal.BLUE_LINE, "s"),
        ("V", "Animation", pal.ROSE, pal.ROSE_LINE, "o"),
        ("SV", "Scenario + animation", pal.ROSE, pal.ROSE_LINE, "s"),
    ]
    for x, (code, title, fill, _, marker) in zip([5, 88, 202, 278], symbols, strict=True):
        key(fig, x, 23, marker, fill, f"{title} ({code})", hollow=marker == "o", size=6.6)
    rows = names if human else MODELS
    top, step = 34, 17
    ax = axes(fig, 82, top, 278, step * len(rows))
    prepare(ax, ticks, limits, len(rows))
    for i, name in enumerate(rows):
        y = top + i * step
        label(fig, 2, y + step / 2, name, bold=human and i == 0)
        if i:
            rule(fig, 2, 365, y, lw=0.65 if human and i == 1 else 0.32)
        available = [symbol for symbol in symbols if (name, symbol[0]) in scores.index]
        assert len(available) == (4 if name in VISUAL_MODELS or name == "Human halves" else 2)
        for j, (code, _, fill, edge, marker) in enumerate(available):
            value = scores.at[(name, code)]
            assert limits[0] <= value <= limits[1]
            ax.plot(
                value,
                i + (j - (len(available) - 1) / 2) / 4,
                marker=marker,
                mec=edge,
                mfc="white" if marker == "o" else fill,
                ms=3.25,
                mew=0.85,
                linestyle="none",
            )


def disagreement():
    fig = canvas(274)
    amb = pd.read_csv(OUT / "ambiguity.csv").query("metric=='entropy_rho'")
    scores = amb.set_index(["model", "task"]).estimate
    assert len(scores) == 38 and scores.index.is_unique
    label(fig, 2, 7, "Agreement on which movements divide observers", bold=True, size=TITLE)
    label(fig, 367, 7, "Spearman correlation of entropy", ha="right", size=6.6, color=MUTE)
    condition_rows(
        fig, scores, ticks=[-0.2, 0, 0.2, 0.4, 0.6, 0.8], limits=(-0.23, 0.87), human=True
    )
    export(fig, "disagreement", section="supplementary")


def assistance():
    fig = canvas(392)
    d = pd.read_csv(RESULTS / "supplementary_data_4/panels.csv").query(
        "metric=='Brier' & reference==source & weight=='3' & model in @MODELS"
    )
    gains = d.pivot(index=["model", "reference"], columns="n", values="smooth_gain")
    assert gains.shape == (34, 4) and gains.notna().all().all()
    sizes = [3, 6, 12, 18]
    heading(fig, 2, 7, "a", "Gain over frequency smoothing with three raters")
    label(fig, 367, 7, "Brier score reduction", ha="right", size=6.6, color=MUTE)
    condition_rows(fig, gains[3], ticks=np.arange(-3, 5) / 100, limits=(-0.031, 0.041))
    heading(fig, 2, 271, "b", "Gain over frequency smoothing by group size")
    key(fig, 5, 384, "D", INK, "Median", size=6.6)
    ax = axes(fig, 42, 284, 318, 76)
    for (_, ref), row in gains[sizes].iterrows():
        ax.plot(range(4), row, lw=0.6, alpha=0.62, color=pal.BLUE if "D" in ref else pal.ROSE)
    ax.axhline(0, ls="--", color=MUTE, lw=0.6)
    medians = gains[sizes].median()
    ax.plot(range(4), medians, color=INK, lw=1.2, marker="D", ms=3)
    for i, value in enumerate(medians):
        ax.text(
            i,
            -24 / 76,
            f"{value:.4f}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="center",
            color=INK,
            weight="bold",
            size=6.6,
        )
    ax.set(
        xticks=range(4),
        xticklabels=[f"{n} raters" for n in sizes],
        yticks=[-0.02, 0, 0.02, 0.04],
        ylabel="Brier score reduction",
        ylim=(-0.027, 0.042),
        xlim=(-0.16, 3.16),
    )
    ax.grid(axis="y")
    export(fig, "assistance")


def run():
    shared_figures()
    overview()
    agreement()
    context()
    visual()
    export(paired_accuracy_figure(), "modal_accuracy")
    assistance()
    disagreement()
