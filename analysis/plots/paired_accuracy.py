"""Compare the same forecasts with the intended label and the condition-specific human mode."""

import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from ..paper import RESULTS
from ..paper.study import VISUAL_MODELS
from . import palette as pal
from .accuracy_plot import (
    PAIRED_HEIGHT,
    PLOT_HEIGHT,
    SINGLE_HEIGHT,
    TEXT_ONLY,
    accuracy_key,
    gradient,
)
from .shared import effect
from .style import GRID, MUTE, WIDTH, axes, canvas, heading, label, rule, zero_line

SOURCE = RESULTS / "source_data"
TOP = 59
BOTTOM = TOP + PLOT_HEIGHT
SCALE = Normalize(15, 65)
COLUMNS = (68, 223)


def draw_row(ax, model, y, series, description):
    marker, ink, cmap = (
        ("o", pal.BLUE_INK, pal.ACCURACY_BLUE)
        if description
        else ("s", pal.ROSE_INK, pal.ACCURACY_ROSE)
    )
    before, after = series.loc[["D", "SD"] if description else ["V", "SV"]]
    assert 15 <= min(before, after) <= max(before, after) <= 65
    xs = [before, 100 + after]
    band = gradient(ax, xs, y, [before, after], cmap, SCALE, 2.25)
    band.set_label(model)
    for j, (x, value) in enumerate(zip(xs, [before, after], strict=True)):
        color = cmap(SCALE(value))
        ax.plot(
            x,
            y,
            marker=marker,
            color=color,
            mfc=color if j else "white",
            ms=4.25,
            mew=0.85,
            ls="none",
        )
        ax.annotate(
            f"{value:.1f}",
            (x, y),
            xytext=(4 if j else -4, 0),
            textcoords="offset points",
            size=6.5,
            color=ink,
            ha="left" if j else "right",
            va="center",
            annotation_clip=False,
            bbox={"fc": "white", "ec": "none", "pad": 0.28},
        )
    ax.text(
        1.248,
        y,
        f"{after - before:+.2f}".replace("-", "−"),
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="center",
        weight="bold",
        size=6.7,
    )


def accuracy_panels(fig, cells):
    label(fig, 2, 7, "Modal accuracy (%)", bold=True, size=7.5)
    accuracy_key(fig, 131, "Description", "o", pal.BLUE, pal.ACCURACY_BLUE, SCALE)
    accuracy_key(fig, 252, "Animation", "s", pal.ROSE, pal.ACCURACY_ROSE, SCALE)
    rule(fig, 2, 368, 15)
    label(fig, 2, 39, "Model", bold=True)
    for ix, (title, reference) in enumerate(
        [("Intended emotion", "intended"), ("Observers’ top label", "human_vote")]
    ):
        x = COLUMNS[ix]
        table = cells.pivot(index="model", columns="task", values=reference)
        heading(fig, x, 25, "ab"[ix], title)
        start = x + 6
        width = 111
        ax = axes(fig, start, TOP, width, PLOT_HEIGHT)
        ax.set(
            xlim=(0, 180),
            ylim=(PLOT_HEIGHT, 0),
            yticks=[],
            xticks=[0, 40, 80, 100, 140, 180],
            xticklabels=["0", "40", "80"] * 2,
        )
        ax.xaxis.tick_top()
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="x", labelsize=6.4)
        ax.grid(axis="x", linewidth=0.36)
        for origin, title in ((0, "No scenario"), (100, "With scenario")):
            left = start + width * origin / 180
            label(fig, left + width * 40 / 180, 39, title, size=6.8, bold=True, ha="center")
            rule(fig, left, left + width * 80 / 180, TOP, color=MUTE)
        label(fig, x + 145, 39, "Change", ha="right", size=6.65, bold=True)
        top = 0
        for model in (*VISUAL_MODELS, *TEXT_ONLY):
            paired = model in VISUAL_MODELS
            h = PAIRED_HEIGHT if paired else SINGLE_HEIGHT
            center = top + h / 2
            if ix == 0:
                label(fig, 2, TOP + center, model, size=6.9)
                if top:
                    rule(
                        fig,
                        2,
                        368,
                        TOP + top,
                        lw=0.38,
                        color=GRID if top <= len(VISUAL_MODELS) * PAIRED_HEIGHT else pal.MIST,
                    )
            draw_row(ax, model, center - 5 if paired else center, table.loc[model], True)
            if paired:
                draw_row(ax, model, center + 5, table.loc[model], False)
            top += h


def effect_panels(fig, estimates):
    top = BOTTOM + 19
    rule(fig, 2, 368, top - 11)
    label(fig, 2, top, "Mean effects (%)", bold=True)
    for i, title in enumerate(["Scenario (12)", "Format (5)", "Interaction (5)"]):
        label(fig, 2, top + 22 + 18 * (i + 0.5), title, size=6.9)
    for ix, (title, reference) in enumerate(
        [("Intended emotion", "intended"), ("Observers’ top label", "human_vote")]
    ):
        x = COLUMNS[ix]
        heading(fig, x, top, "cd"[ix], title)
        ax = axes(fig, x + 2, top + 22, 70, 54)
        ax.set(ylim=(2.5, -0.5), xlim=(-25, 25), xticks=[-20, 0, 20], yticks=[])
        ax.grid(axis="x")
        zero_line(ax)
        label(fig, x + 145, top + 12, "Estimate [95% CI]", bold=True, ha="right", size=6.5)
        for i, row in estimates.iloc[:3].iterrows():
            v, lo, hi = [row[reference + suffix] for suffix in ("", "_low", "_high")]
            assert -25 < lo < v < hi < 25
            effect(ax, i, v, lo, hi)
            y = top + 22 + 18 * (i + 0.5)
            label(fig, x + 96, y, f"{v:+.2f}".replace("-", "−"), ha="right", bold=True, size=6.5)
            label(fig, x + 145, y, f"[{lo:.2f}, {hi:.2f}]".replace("-", "−"), ha="right", size=6.5)


def paired_accuracy_figure():
    fig = canvas(BOTTOM + 111)
    # Shared model labels align the same forecasts in both columns.
    fig.add_artist(
        Line2D(
            [218.5 / WIDTH] * 2,
            [9 / (BOTTOM + 111), 1 - 19 / (BOTTOM + 111)],
            transform=fig.transFigure,
            lw=0.45,
            color=GRID,
            zorder=0,
        )
    )
    accuracy_panels(fig, pd.read_csv(SOURCE / "fig6_vote_by_model.csv"))
    effect_panels(fig, pd.read_csv(SOURCE / "fig6_vote_effects.csv"))
    return fig
