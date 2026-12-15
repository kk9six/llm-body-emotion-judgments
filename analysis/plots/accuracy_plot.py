"""Observed modal accuracy and paired factorial contrasts for the article."""

from ..paper.study import MODELS, VISUAL_MODELS
from .style import axes, key, label

EFFECT_LABELS = ("Adding a scenario", "Animation vs description", "Interaction")
TEXT_ONLY = tuple(name for name in MODELS if name not in VISUAL_MODELS)
PAIRED_HEIGHT, SINGLE_HEIGHT = 23, 14
PLOT_HEIGHT = len(VISUAL_MODELS) * PAIRED_HEIGHT + len(TEXT_ONLY) * SINGLE_HEIGHT


def gradient(ax, xs, y, scores, cmap, scale, height):
    # Two identical rows of vertex colors give a continuous horizontal
    # gradient in PDF and SVG. Only the two endpoints are measurements.
    return ax.pcolormesh(
        xs,
        [y - height / 2, y + height / 2],
        [scores, scores],
        cmap=cmap,
        norm=scale,
        shading="gouraud",
        zorder=1.8,
    )


def accuracy_key(fig, x, name, marker, base, cmap, scale):
    key(fig, x, 7, marker, base, name)
    decimals = 0 if scale.vmin.is_integer() and scale.vmax.is_integer() else 1
    start, end = (62, 96) if not decimals else (67, 94)
    label(fig, x + start - 3, 7, f"{scale.vmin:.{decimals}f}%", size=6.4, ha="right")
    label(fig, x + end + 3, 7, f"{scale.vmax:.{decimals}f}%", size=6.4)
    strip = axes(fig, x + start, 5, end - start, 4)
    strip.set_axis_off()
    gradient(strip, [0, 1], 0, [scale.vmin, scale.vmax], cmap, scale, 1)
