"""Shared colors for the article and supplementary figures."""

from matplotlib.colors import LinearSegmentedColormap

# The four stops in the supplied rose and blue heatmap. Preserve the original
# metrics by mapping the scores directly, with no standardization of rows.
ROSE = "#D98080"
BLUSH = "#F5E7E3"
MIST = "#EEF1F2"
BLUE = "#6FA8CE"
# Related darker tones for 6–7 pt colored text, thin lines and marker outlines.
BLUE_INK = "#416F91"
ROSE_INK = "#A25050"
BLUE_LINE = "#568EB5"
ROSE_LINE = "#C56B6B"
# Two-stop ramps of similar lightness for equal accuracies in Fig. 6a,b.
# Linear RGB interpolation also matches the shading in the vector artwork.
ACCURACY_BLUE = LinearSegmentedColormap.from_list("description", ["#A5D5F4", "#063764"], N=4096)
ACCURACY_ROSE = LinearSegmentedColormap.from_list("animation", ["#FFBFC8", "#740D33"], N=4096)
OTHER = "#DFE5E8"
SADNESS = BLUE
JOY = ROSE

# Identical scales in Fig. 3 and Supplementary Fig. 4. Reverse the normalized
# divergence before looking up a color, so blue always means closer agreement.
LIMITS = ((0.13, 0.50), (0.25, 0.74))
AGREEMENT = LinearSegmentedColormap.from_list(
    "agreement", [(0, ROSE), (0.48, BLUSH), (0.52, MIST), (1, BLUE)]
)
# Percentages have a natural zero and no signed interpretation.
FREQUENCY = LinearSegmentedColormap.from_list("frequency", [MIST, BLUE])
