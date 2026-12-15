"""Study definitions, paths and participant-level inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis import CONDITIONS as CONDITIONS
from analysis import EMOTIONS, TIPI_TRAITS
from analysis.protocol_data import EXPECTED_STATE_EMPATHY_SUBSCALES, LoadedData, zscore

TEXT = (0, 1, 3)
VIS = (2, 4)
MODELS = (
    "GPT-5.5",
    "GPT-6.2 Astra",
    "Gemini 3.8 Flash",
    "Gemini 4 Neon",
    "GPT-OSS 120B",
    "GPT-OSS 20B",
    "Muse-Glimmer 30B",
    "GLM-4.7 Flash",
    "Gemma 4 31B",
    "Gemma 3 27B",
    "Qwen 3.8 27B",
    "Qwen 4",
    "GPT-5.5 (100)",
)
SEED = 20260805


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data"
STIM = INPUT / "stimuli.csv"
RESULTS = ROOT / "results"
OUTPUT = ROOT / "output"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(path, index=False)


def release(individual=True):
    """Join pseudonymized trials to stimuli and participants, adding scores when requested."""
    from .ratings import read_tables

    p, s, l, g = read_tables(individual)
    if individual:
        for col in (
            *TIPI_TRAITS,
            *EXPECTED_STATE_EMPATHY_SUBSCALES,
            "state_empathy_total",
            "alexithymia_total",
            "momentary_valence",
            "momentary_arousal",
        ):
            p["z_" + col] = zscore(p[col])
    s["item_id"] = s.intended_emotion + "|" + s.performer_id + "|" + s.scenario_id
    s["source_recognition_accuracy"] = np.nan
    assert s.item_id.is_unique

    def trials(f):
        return (
            f.join(s.drop(columns="intended_emotion"), on="stimulus_id")
            .join(p.drop(columns="condition"), on="participant_id")
            .rename(columns={"stimulus_id": "trial_id"})
        )

    return LoadedData(
        p.reset_index(),
        trials(l),
        trials(g),
        s.reset_index(),
        pd.DataFrame(),
        {"emotion_labels": list(EMOTIONS)},
    )
