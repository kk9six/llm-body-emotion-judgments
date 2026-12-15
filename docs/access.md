# Data access and reuse

The study recorded informed consent and received approval from the Institutional Review Board of the Nara Institute of Science and Technology under 2023-I-38.

## Participant data on the Open Science Framework (OSF)

The six pseudonymized CSVs are distributed together in `participant-data.zip` on OSF. For access to the participant archive, contact the corresponding authors listed below. The preregistration links in the README refer to study protocols.

Extract the ZIP at the repository root, alongside `reproduce.py`. It adds these files to the existing subdirectories.

| Directory | Files supplied by OSF |
|---|---|
| `data/ratings/` | `participants.csv`, `label_trials.csv`, `grid_trials.csv` |
| `data/individual/` | `scores.csv`, `label_behavior.csv`, `grid_behavior.csv` |

For example, run the following from the repository root, replacing the path with the location of your download.

```sh
python -m zipfile -e /path/to/participant-data.zip .
python reproduce.py all
```

Git ignores the six local files and generated results. Keep the participant files, individual-level outputs and their archives out of public Git history. The [data dictionary](codebook.md) explains the join keys and scoring.

## GitHub data

The repository contains the [aggregate response distributions](../data/human_counts.csv), [model forecasts](../data/forecasts.csv), [bilingual descriptions](../data/descriptions/), [neutralized scenarios](../data/stimuli.csv), [prompt templates](../prompts/) and aggregate results. The counts analysis runs with these files alone. The figure command adds individual accuracy points to Fig. 2a only when the OSF ratings are present.

## Participant privacy

The participant codes link emotion judgments and Affect Grid responses to questionnaire scores, trial order, timing and click summaries. The release excludes the original participant identifiers and the key linking them to the published codes. Treat the records as pseudonymized. Please respect participant privacy and avoid attempts to identify people.

The personality analysis groups readers by their questionnaire scores. Five of the ten exact-profile groups contain one reader each. The summary tables use codes A–J, and the GitHub results omit estimates for single-reader groups. The full analysis reproduces them locally from the OSF data. See the [data dictionary](codebook.md) for the grouping rules.

## Original motion data and other study materials

The 180 performances were selected from DIEM-A. Visit the [DIEM-A dataset website](https://www.cr-ict.riec.tohoku.ac.jp/diem-a/) for access to the original motion data.

Motion recordings, meshes, animations, avatar frames, unedited performer scenarios and questionnaire instruments are outside this package. Raw JATOS exports, provider logs, generated interpretations and model weights are also excluded.

## Reuse

No reuse license is specified for this version of the code or data. Contact the corresponding authors, Miao Cheng and Monica Perusquia-Hernandez, about reuse terms and additional study materials. Third-party materials retain their own terms.
