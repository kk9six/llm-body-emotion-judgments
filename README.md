# Large language models augment human estimates of emotion judgments of body movement but fail to replicate interpretive diversity

Analysis code and data for **Large language models augment human estimates of emotion judgments of body movement but fail to replicate interpretive diversity**.

Huakun Liu, Xin Wei, Miao Cheng, Felix Dollack, Victor Schneider, Chien-Chung Chen, Hideaki Uchiyama, Kiyoshi Kiyokawa and Monica Perusquia-Hernandez

[Study 1 preregistration](https://osf.io/2wycn/) · [Study 2 preregistration](https://osf.io/grsye/) · [Data dictionary](docs/codebook.md) · [Manuscript guide](docs/manuscript.md) · [Results inventory](docs/tables.csv)

## Study data

For access to the original motion data used in this study, visit the [DIEM-A dataset website](https://www.cr-ict.riec.tohoku.ac.jp/diem-a/). See [access and reuse](docs/access.md) for participant privacy, materials outside the release and reuse terms.

Each of 180 observers judged 180 performances in one of five conditions. **[Participant data are available only on OSF](https://osf.io/bf75k/)** in `participant-data.zip`. See the [access guide](docs/access.md) for file locations and setup. The GitHub repository contains the code, aggregate results, bilingual study texts, model forecasts and prompts.

| Study material | Files |
|---|---|
| Performances and text stimuli | [Item key, intended labels and neutralized scenarios](data/stimuli.csv) and [English and Japanese movement descriptions](data/descriptions/) |
| Human judgments | [900 aggregate response distributions](data/human_counts.csv) on GitHub. [Trial responses, scores and behavior on OSF](https://osf.io/bf75k/). |
| Model forecasts | [8,280 primary and 540 generic sensitivity forecasts](data/forecasts.csv), [1,800 single-trait forecasts](data/individual/single_trait.csv) and [1,800 full-profile forecasts](data/individual/full_profile.csv) |
| Elicitation procedure | [Generic templates](prompts/README.md), [20 personality templates](prompts/personality/) and [model settings](results/supplementary_data_2/audit/settings.csv) |

Use `stimulus_id` to link performances across the study. Pair human responses and behavior on both `participant_id` and `stimulus_id`. See the [data dictionary](docs/codebook.md) for scoring and the one missing label.

## Run the analyses

Use Python 3.12 from the folder containing this README.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py counts
```

For the full analysis, download `participant-data.zip` from [OSF](https://osf.io/bf75k/), extract it into the repository root, and run `python reproduce.py all`. The full run takes several minutes and writes to `output/`, leaving `data/` and `results/` unchanged. It also prints the temporal cue counts for the bilingual descriptions.

| To run a single stage | What it computes |
|---|---|
| `python reproduce.py counts` | Agreement, randomization tests, robustness and modal recognition from item counts |
| `python reproduce.py ratings` | Requires OSF. Observer accuracy, split halves, paired changes, ambiguity and panel simulations |
| `python reproduce.py individual` | Requires OSF. Mixed models, individual differences, behavioral analyses and personality-conditioned forecasts |

Running `python reproduce.py` without arguments runs `counts`. The earlier command `python reproduce.py public` also runs this stage. For a prompt example, run `python -m analysis.materials --task SD`. Use `python -m analysis.materials --cues` for just the temporal cue counts.

## Results and figures

The [results inventory](docs/tables.csv) maps 89 of 92 numerical tables to analysis stages. The other three document allocation, provider settings and a historical comparison. Browse the [figure source data](results/source_data/README.md) or the supplementary results for [human judgments](results/supplementary_data_1/README.md), [model agreement](results/supplementary_data_2/README.md), [changes and ambiguity](results/supplementary_data_3/README.md) and [small panels](results/supplementary_data_4/README.md).

To draw the figures directly from the archived tables, run these commands in the activated environment. The numerical analyses can be skipped for this step.

```sh
python -m pip install -r requirements-figures.txt
python reproduce.py figures
```

The command writes seven main and seven supplementary PDFs under `output/figures/`. Fig. 2a shows group estimates alone unless you extract the OSF data first, in which case it also shows individual observer accuracies. Fig. 1a marks the position of seven omitted DIEM-A avatar frames. Matplotlib falls back to DejaVu Sans if Liberation Sans is unavailable, which can affect spacing.
