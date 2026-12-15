"""Vector artwork in PDF points at the manuscript's 31-pica text width."""

from io import BytesIO

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont

# Neutral furniture and statistical summaries.
INK = "#182d36"
MUTE = "#516470"
GRID = "#d6e0e1"
DIVIDER = "#98adb1"
BAND = "#f2f6f6"

# The movement cue is independent of the presence of a scenario.
DESCRIPTION = "#006c70"
ANIMATION = "#a85310"
CONDITION_COLORS = (MUTE, DESCRIPTION, ANIMATION, DESCRIPTION, ANIMATION)
NO_SCENARIO = "#415766"
WITH_SCENARIO = "#86467d"
CONTEXT_CHANGE = "#234a69"
# Joy, sadness and all remaining choices belong only to the two example bars.
RESPONSES = ("#314b70", "#d8a4b2", "#e8edef")
# The matrices use ordered lightness. Only the confusion matrices need the
# full dark tail. Agreement values stay dark-on-light at the smallest size.
AGREEMENT = ("#f8fbfa", "#b9ded8", "#50978f")
CHOICES = (*AGREEMENT[:2], "#468782", "#0f4852", "#09263d")
AGREEMENT_MAP = LinearSegmentedColormap.from_list("agreement", AGREEMENT)
CHOICE_MAP = LinearSegmentedColormap.from_list("choices", CHOICES)

WIDTH = 31 * 12 * 72 / 72.27
BODY = 7.0
SMALL = 6.6
TITLE = 7.5
LETTER = 8.0
INTERVAL = 0.95
MARK = 3.8
CAP = 1.35
ZERO_WIDTH = 0.72
ZERO_DASH = (0, (2.7, 2.2))


def setup():
    try:
        findfont(FontProperties(family="Liberation Sans"), fallback_to_default=False)
        font = "Liberation Sans"
    except ValueError:
        font = "DejaVu Sans"
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "emotion-perception",
            "font.family": font,
            "font.size": BODY,
            "axes.linewidth": 0.55,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTE,
            "xtick.color": MUTE,
            "ytick.color": INK,
            "xtick.labelsize": SMALL,
            "ytick.labelsize": BODY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "xtick.major.size": 2.0,
            "ytick.major.size": 0,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 3.5,
            "legend.frameon": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.4,
            "lines.linewidth": 1.0,
            "lines.markersize": 4.2,
            "lines.markeredgewidth": 0.8,
            "savefig.bbox": None,
        }
    )


def canvas(height):
    setup()
    return plt.figure(figsize=(WIDTH / 72, height / 72))


def axes(fig, x, top, w, h):
    height = fig.get_figheight() * 72
    return fig.add_axes([x / WIDTH, 1 - (top + h) / height, w / WIDTH, h / height])


def label(fig, x, top, s, *, bold=False, size=BODY, color=INK, ha="left", **kw):
    return fig.text(
        x / WIDTH,
        1 - top / (fig.get_figheight() * 72),
        s,
        va="center",
        ha=ha,
        color=color,
        size=size,
        weight="bold" if bold else "normal",
        **kw,
    )


def heading(fig, x, top, letter, title):
    label(fig, x, top, letter, bold=True, size=LETTER)
    label(fig, x + 11, top, title, bold=True, size=TITLE)


def rule(fig, x, xend, top, color=GRID, lw=0.6):
    y = 1 - top / (fig.get_figheight() * 72)
    fig.add_artist(
        plt.Line2D(
            [x / WIDTH, xend / WIDTH],
            [y, y],
            transform=fig.transFigure,
            lw=lw,
            color=color,
            solid_capstyle="butt",
        )
    )


def key(fig, x, top, marker, color, title, *, hollow=False, size=BODY):
    fig.add_artist(
        plt.Line2D(
            [x / WIDTH],
            [1 - top / (fig.get_figheight() * 72)],
            marker=marker,
            markersize=MARK,
            markerfacecolor="white" if hollow else color,
            color=color,
            transform=fig.transFigure,
        )
    )
    label(fig, x + 7, top, title, size=size)


def zero_line(ax):
    ax.axvline(0, color=MUTE, lw=ZERO_WIDTH, ls=ZERO_DASH, zorder=1.5)


def save_pub_set(fig, out_dir, stem, formats=("pdf",)):
    """Keep the physical canvas fixed and the text editable in both vector formats."""
    out_dir.mkdir(exist_ok=True, parents=True)
    for fmt in formats:
        kwargs = {}
        if fmt == "pdf":
            kwargs["metadata"] = {"Creator": "analysis.plots", "CreationDate": None}
        elif fmt == "svg":
            kwargs["metadata"] = {"Date": None}
        elif fmt == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        else:
            raise ValueError(fmt)
        # Buffer the many small TIFF writes before copying to a shared volume.
        with BytesIO() as buffer:
            fig.savefig(buffer, format=fmt, dpi=600, **kwargs)
            (out_dir / f"{stem}.{fmt}").write_bytes(buffer.getbuffer())
