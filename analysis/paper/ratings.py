"""Validate the four release tables and reproduce the descriptive study summaries."""

import pandas as pd
from scipy.stats import sem, t

from . import CONDITIONS, INPUT, STIM, save

KEY = ["participant_id", "stimulus_id"]


def missing_inputs(*, individual=False):
    files = ["ratings/participants.csv", "ratings/label_trials.csv", "ratings/grid_trials.csv"]
    if individual:
        files += [
            "individual/scores.csv",
            "individual/label_behavior.csv",
            "individual/grid_behavior.csv",
        ]
    return [name for name in files if not (INPUT / name).is_file()]


def read_tables(individual=False):
    def read(group, name):
        f = pd.read_csv(INPUT / group / (name + ".csv"), dtype={"stimulus_id": str})
        if f.isna().any().any():
            raise ValueError(f"Unexpected missing values in {name}")
        return f

    participants = read("ratings", "participants")
    labels = read("ratings", "label_trials")
    grids = read("ratings", "grid_trials")
    stimuli = pd.read_csv(STIM, dtype={"stimulus_id": str})[
        ["stimulus_id", "intended_emotion", "performer_id", "scenario_id"]
    ]
    if individual:

        def add(frame, key, name):
            extra = read("individual", name)
            joined = frame.merge(extra, on=key, validate="one_to_one")
            if len(frame) != len(joined) or len(extra) != len(joined):
                raise ValueError(f"Inconsistent identifiers in {name}")
            return joined

        participants = add(participants, "participant_id", "scores")
        labels = (
            add(labels, KEY, "label_behavior")
            .sort_values(["participant_id", "trial_order"])
            .reset_index(drop=True)
        )
        grids = (
            add(grids, KEY, "grid_behavior")
            .sort_values(["participant_id", "trial_order"])
            .reset_index(drop=True)
        )
        pairs = labels.merge(grids, on=KEY, suffixes=("_label", "_grid"))
        assert len(pairs) == 32399
        assert (pairs.response_mode_index_label + pairs.response_mode_index_grid).eq(1).all()
        assert pairs.trial_order_label.eq(pairs.trial_order_grid).all()
    participants = participants.set_index("participant_id")
    stimuli = stimuli.set_index("stimulus_id")
    if not participants.index.is_unique or not stimuli.index.is_unique:
        raise ValueError("Duplicate participant or stimulus identifier")
    if participants.condition.value_counts().to_dict() != dict.fromkeys(CONDITIONS, 36):
        raise ValueError("Unexpected participant counts by condition")
    if len(stimuli) != 180 or stimuli.intended_emotion.nunique() != 12:
        raise ValueError("Unexpected stimulus set")

    for frame in (labels, grids):
        if frame.duplicated(["participant_id", "stimulus_id"]).any():
            raise ValueError("A participant has multiple responses to one stimulus in one mode")
        frame["condition"] = frame.participant_id.map(participants.condition)
        frame["intended_emotion"] = frame.stimulus_id.map(stimuli.intended_emotion)
        if frame[["condition", "intended_emotion"]].isna().any().any():
            raise ValueError("A trial has an unknown participant or stimulus")
        if individual and (
            not frame.response_mode_index.isin([0, 1]).all() or not frame.rt_ms.gt(0).all()
        ):
            raise ValueError("Invalid response mode index or response time")
    if len(labels) != 32_399 or len(grids) != 32_400:
        raise ValueError("Unexpected trial counts")
    coverage = labels.groupby("condition").size().to_dict()
    if coverage != {name: 6479 if name == "scenario" else 6480 for name in CONDITIONS}:
        raise ValueError("Unexpected label-response coverage")
    if not labels.selected_emotion.isin(stimuli.intended_emotion).all():
        raise ValueError("Unknown emotion label")
    if not labels.correct.eq(labels.selected_emotion.eq(labels.intended_emotion)).all():
        raise ValueError("Correctness differs from the stimulus key")
    if not (grids.valence.between(1, 9) & grids.arousal.between(1, 9)).all():
        raise ValueError("Affective Grid value outside the recorded scale")
    if individual and not grids.extra_grid_clicks.eq((grids.grid_clicks - 1).clip(lower=0)).all():
        raise ValueError("Extra grid clicks differ from the recorded click count")
    return participants, stimuli, labels, grids


def recognition_summary(labels, stimuli):
    rows = []
    emotions = sorted(stimuli.intended_emotion.unique())
    for condition in CONDITIONS:
        block = labels.loc[labels.condition == condition]
        accuracies = block.groupby("participant_id").correct.mean()
        margin = t.ppf(0.975, len(accuracies) - 1) * sem(accuracies)
        confusion = pd.crosstab(block.intended_emotion, block.selected_emotion)
        confusion = confusion.reindex(index=emotions, columns=emotions, fill_value=0)
        f1 = [
            2 * confusion.at[e, e] / (confusion.loc[e].sum() + confusion[e].sum()) for e in emotions
        ]
        rows.append(
            {
                "condition": condition,
                "participants": len(accuracies),
                "label_trials": len(block),
                "correct": int(block.correct.sum()),
                "accuracy": block.correct.mean(),
                "ci95_low": accuracies.mean() - margin,
                "ci95_high": accuracies.mean() + margin,
                "macro_f1": sum(f1) / len(f1),
            }
        )
    return pd.DataFrame(rows)


def response_time_summary(labels, grids):
    rows = []
    for mode, frame in (("Emotion selection", labels), ("Affective Grid", grids)):
        for index, order in enumerate(("First response", "Second response")):
            for condition in CONDITIONS:
                times = frame.loc[
                    (frame.condition == condition) & (frame.response_mode_index == index), "rt_ms"
                ]
                seconds = times[times.between(1, 240_000)] / 1000
                rows.append(
                    {
                        "response_type": mode,
                        "response_order": order,
                        "condition": condition,
                        "retained_trials": len(seconds),
                        "excluded_trials": len(times) - len(seconds),
                        "median_seconds": seconds.median(),
                        "q1_seconds": seconds.quantile(0.25),
                        "q3_seconds": seconds.quantile(0.75),
                        "mean_seconds": seconds.mean(),
                    }
                )
    return pd.DataFrame(rows)


def run(out, *, fit_factorial=True):
    from . import release
    from .human import factorial

    data = release(individual=False)
    table = recognition_summary(data.label_trials, data.stimulus)
    save(out / "release/recognition_by_condition.csv", table)
    print(table.to_string(index=False))
    if fit_factorial:
        factorial(data, out / "human", [], adjusted=False)
