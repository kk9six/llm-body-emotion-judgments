"""Inspect task prompts and count temporal cues in the bilingual descriptions."""

import argparse
import csv
import json
import re
from functools import cache
from pathlib import Path

from analysis import EMOTIONS

ROOT = Path(__file__).resolve().parents[1]
TEXT = {"D": "motion", "S": "scenario", "SD": "scenario_and_motion"}


def read_items(name):
    with (ROOT / "data" / name).open(encoding="utf-8", newline="") as stream:
        return {row["stimulus_id"]: row for row in csv.DictReader(stream)}


@cache
def quoted_requests():
    """Earlier 100-choice batches also used a different field order for SD."""
    with (ROOT / "data/forecasts.csv").open(encoding="utf-8", newline="") as stream:
        return {
            (r["task"], r["stimulus_id"])
            for r in csv.DictReader(stream)
            if r["total"] == "100" and r["quoted_commas"] == "1"
        }


def prompt(task, stimulus, total=36, *, frames=False):
    """Fill one generic template using only the evidence for the assigned condition."""
    item = {"id": stimulus["stimulus_id"]}
    if task in ("S", "SD", "SV"):
        item["scenario_description"] = stimulus["scenario_en"]
    if task in ("D", "SD"):
        item["motion_description"] = stimulus["description_en"]
    prefix = ""
    evidence = ""
    if task in TEXT:
        suffix = "_36" if total == 36 else ""
        filename = f"perceive_from_given_{TEXT[task]}{suffix}.txt"
    else:
        if task not in ("V", "SV") or total != 36:
            raise ValueError("Only 36-choice forecasts used visual inputs.")
        filename = "perceive_from_visualized_motion.txt"
        evidence = "Judge only the visible movements in the attached video."
        if task == "SV":
            evidence = "Use the scenario as context and the visible movements in the attached video as evidence."
        if frames:
            prefix = "The video is supplied as consecutive images in chronological order, sampled at 4 frames per second.\n\n"
    template = (ROOT / "prompts" / filename).read_text(encoding="utf-8").strip()
    if total == 100 and (task, item["id"]) in quoted_requests():
        template = template.replace(
            "Do not use commas in the interpretation field.",
            "Quote the interpretation field if it contains commas.",
        )
        if task == "SD":
            item["scenario_description"] = item.pop("scenario_description")
    return prefix + template.format(
        total=total,
        evidence=evidence,
        emotions=", ".join(EMOTIONS),
        items=json.dumps([item], ensure_ascii=False, indent=2),
    )


def cue_counts(rows):
    patterns = {
        "order_ja": "その後|それから|次に|次いで|最後に|続いて|てから|でから|た後|ながら",
        "order_en": r"\b(?:then|finally|while|whilst|meanwhile|as)\b",
        "speed_ja": "突然|素早く|すばやく|さっと",
        "speed_en": r"\b(?:suddenly|quick|quickly|swift)\b",
    }
    return {
        name: sum(
            bool(re.search(pattern, row["description_" + name[-2:]], re.IGNORECASE)) for row in rows
        )
        for name, pattern in patterns.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*TEXT, "V", "SV"], default="S")
    parser.add_argument("--id", default="8a91000e")
    parser.add_argument("--total", type=int, choices=[36, 100], default=36)
    parser.add_argument("--frames", action="store_true")
    parser.add_argument(
        "--cues",
        action="store_true",
        help="Count temporal cues in the descriptions instead of printing a prompt",
    )
    args = parser.parse_args()
    stimuli = read_items("stimuli.csv")
    if args.id not in stimuli:
        parser.error("Unknown stimulus ID")
    item = stimuli[args.id]
    if args.cues or args.task in ("D", "SD"):
        descriptions = read_items("descriptions/motion.csv")
        assert descriptions.keys() == stimuli.keys()
        if args.cues:
            print(cue_counts(descriptions.values()))
            return
        item.update(descriptions[args.id])
    if args.task in ("V", "SV") and args.total != 36:
        parser.error("Visual inputs used 36 simulated choices.")
    print(prompt(args.task, item, args.total, frames=args.frames))


if __name__ == "__main__":
    main()
