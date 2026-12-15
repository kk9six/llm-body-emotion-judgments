"""Load the accepted forecasts and human responses for comparative analyses."""

import numpy as np
import pandas as pd
from scipy.special import entr

from analysis.paper import EMOTIONS
from analysis.paper import MODELS as ALL_MODELS
from analysis.paper.alignment import load, norm, observers

from . import OUTPUT as DATA

SAVED = DATA
OUT = DATA / "comparative"
MODELS = ALL_MODELS[:12]
VISUAL = (1, 2, 3, 6, 8)
VISUAL_MODELS = tuple(MODELS[m] for m in VISUAL)
CONTRASTS = {"SD-D": (3, 1), "SV-V": (4, 2), "V-D": (2, 1), "SV-SD": (4, 3)}
MEASURES = ["target", "modal", "entropy", "top"]
SEED = 20261214


def entropy(x):
    return entr(x).sum(axis=-1) / np.log(12)


def inputs(*, individual=False):
    s, p, _, _, counts = load()
    p = p[:12]
    target = pd.Categorical(s.emotion, categories=EMOTIONS).codes
    assert (target >= 0).all()
    assert (counts.sum(axis=(1, 2)) == [6479, 6480, 6480, 6480, 6480]).all()
    assert np.isfinite(p).all(axis=-1).sum() == 8280
    for t in (2, 4):
        assert tuple(np.flatnonzero(np.isfinite(p[:, t]).all(axis=(1, 2)))) == VISUAL
    assert np.allclose(np.nansum(p, axis=-1)[np.isfinite(p[..., 0])], 1)
    assert np.nanmin(p) >= 0
    return s, p, observers(s, counts) if individual else counts, norm(counts), target


def save(frame, name, folder=OUT):
    folder.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(frame).to_csv(folder / (name + ".csv"), index=False)


def measured(x, target):
    """Last two axes are item and label. Allow fractional credit for ties."""
    mode = x == x.max(axis=-1, keepdims=True)
    ix = (..., np.arange(len(target)), target)
    return np.stack([x[ix], mode[ix] / mode.sum(-1), entropy(x), x.max(-1)], axis=-1)
