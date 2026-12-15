# Human ratings

Download `participant-data.zip` from [OSF](https://osf.io/bf75k/) and [extract it in the repository root](../../docs/access.md). This folder contains the file guide on GitHub.

Each of 180 observers judged 180 performances in one of five conditions. The tables use release-specific participant codes. See the [data dictionary](../../docs/codebook.md#ratings) for condition names and scoring.

| File | Rows | Contents |
|---|---:|---|
| `participants.csv` | 180 | A participant code and assigned condition |
| `label_trials.csv` | 32,399 | Final emotion choice and whether it matches the intended emotion |
| `grid_trials.csv` | 32,400 | Final Affect Grid valence and arousal |

Use `participant_id` to join participants to their trials and `stimulus_id` to join [performance information](../stimuli.csv). To pair the two response modes, start with the grid trials and left join labels on both keys. This preserves one trial with a missing emotion choice. The files are sorted by key. [Behavioral records](../individual/) supply the presentation order and response times.

Run `python reproduce.py ratings` from the repository root for the ratings analyses.
