# Individual differences and response behavior

The score and behavior tables are supplied in [the OSF participant archive](https://osf.io/bf75k/). The two model forecast tables and prompt templates are included on GitHub.

Run `python reproduce.py individual` from the repository root. The analyses use these files and the [human ratings](../ratings/). The [data dictionary](../../docs/codebook.md#individual-differences-and-response-behavior) explains scales, trial exclusions and group definitions.

| File | Rows | How to use it |
|---|---:|---|
| `scores.csv` | 180 | Join questionnaire scores and baseline affect to participants on `participant_id`. |
| `label_behavior.csv` | 32,399 | Join to emotion choices on `participant_id` and `stimulus_id` for order, time, clicks and changes. |
| `grid_behavior.csv` | 32,400 | Join to Affect Grid ratings on the same two keys for order, time and clicks. |
| [single_trait.csv](single_trait.csv) | 1,800 | Ten single-trait forecasts per performance |
| [full_profile.csv](full_profile.csv) | 1,800 | Ten five-trait forecasts per performance |

The last two files contain GPT-5.5 predictions for the description condition. Each row is keyed by `task` and `stimulus_id` and contains 100 choices distributed over 12 emotions. Its [template](../../prompts/personality/) is named `<task>.txt`. Use the D rows with `total = 100` in [forecasts.csv](../forecasts.csv) as the generic baseline.

These tables support linked analyses. Five exact-profile groups each contain a single reader. See [access and reuse](../../docs/access.md) for the scope of the release.
