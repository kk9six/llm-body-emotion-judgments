# Data dictionary

All tables are UTF-8 CSV with a header. Read IDs as strings to preserve leading zeros. A zero is an observed count or score. Empty result fields indicate quantities that are undefined, unavailable or inapplicable. A missing emotion response contributes no count. Do not impute a zero judgment or divide every human vector by 36.

## Conditions

| Task | Participant condition | Evidence |
|---|---|---|
| S | `scenario` | Neutralized scenario |
| D | `described_motion` | Written movement description |
| V | `visualized_motion` | Animated movement |
| SD | `scenario_described_motion` | Scenario and description |
| SV | `scenario_visualized_motion` | Scenario and animation |

People read Japanese and models received English text. In agreement tables, DV and SDSV compare a description forecast with viewers in V and SV, respectively. The label `matched` averages the three text comparisons S, D and SD with equal weight.

## Analysis inputs

### [stimuli.csv](../data/stimuli.csv)

One row per performance. The design crosses five performers, twelve intended emotions and three high-intensity enactments per performer and emotion. The row order is the analysis order and affects seeded resampling.

| Field | Definition |
|---|---|
| `stimulus_id` | Opaque item key shared by every condition and forecast for that performance |
| `intended_emotion` | Emotion assigned to the performer |
| `performer_id`, `scenario_id` | DIEM-A performer code and within-emotion scenario number. The combination with intended emotion is unique. Performers and observers are separate groups. |
| `duration_seconds` | Movement duration in seconds for the timing sensitivity analysis |
| `wording_changed` | True for 18 items whose Japanese movement description in the experiment differed from the selection file. The sensitivity analysis excludes those items. |
| `scenario_en`, `scenario_ja` | Neutralized scenario texts. The 180 items have 168 unique English and 163 unique Japanese strings. Repeated strings are intentional. |

### [human_counts.csv](../data/human_counts.csv)

One row per `task` and `stimulus_id`. The 12 integer columns are counts of the final choices of the corresponding group. There are 899 rows totaling 36 and one S row totaling 35. Divide by the actual row sum to obtain the human distribution.

### [forecasts.csv](../data/forecasts.csv)

One row per `model`, `task` and `stimulus_id`. Join to the human table on both task and stimulus. Use the item key alone to look up the intended emotion. Column order in both count tables is anger, contempt, disgust, fear, gratitude, guilt, jealousy, joy, pride, sadness, shame and surprise.

| Field | Definition |
|---|---|
| `model` | Display name. [Settings](../results/supplementary_data_2/audit/settings.csv) gives the recorded model tag. |
| `total` | Denominator for the forecast. Filter to 36 for the 8,280 primary rows. The 540 rows labeled GPT-5.5 (100) are the separate generic sensitivity series. |
| `retries` | Number of additional attempts recorded for this input |
| `votes` | Positive for 26 accepted Gemma 3 responses recovered as a structured list. The emotion columns already contain the tally. |
| `quoted_commas` | 1 for the 432 generic GPT-5.5 sensitivity requests that permitted quoted commas in the interpretation. All primary requests have 0. |

The primary series has 6,480 text and 1,800 visual distributions. Each vector is a single forecast. Its counts are dependent components of one response. The 3,600 personality-conditioned forecasts are separate from both generic series.

### Example

This example computes observed recognition by condition from the shared counts.

```python
import pandas as pd

items = pd.read_csv("data/stimuli.csv", dtype={"stimulus_id": str})
counts = pd.read_csv("data/human_counts.csv", dtype={"stimulus_id": str})
labels = sorted(items.intended_emotion.unique())
rows = counts.merge(items, on="stimulus_id", validate="many_to_one")
rows["correct"] = rows.apply(lambda row: row[row.intended_emotion], axis=1)
rows["n"] = rows[labels].sum(axis=1)
groups = rows.groupby("task")[["correct", "n"]].sum()
print((100 * groups.correct / groups.n).round(1))
```

The observed percentages are 20.0 for S, 24.4 for D, 33.9 for V, 28.0 for SD and 39.7 for SV. Table 1 uses participant-based intervals. Its point estimates pool trials.

## Participant-level inputs

The [OSF archive](access.md) supplies the participant files. GitHub supplies the model forecasts and study texts. The six participant tables share release-specific codes (`P001` through `P180`). Use `participant_id` for observer-level joins and the pair `participant_id`, `stimulus_id` for trial-level joins. See [access and reuse](access.md) for details about linked records.

### Ratings

Run `python reproduce.py ratings` to recompute 24 reference tables and the individual accuracy points for Fig. 2a using the [ratings files](../data/ratings/).

| File | Key and fields |
|---|---|
| `participants.csv` | 180 unique release-specific `participant_id` values and a `condition`. Each condition contains 36 people. |
| `label_trials.csv` | 32,399 rows keyed by participant and stimulus. `selected_emotion` is the final selection. `correct` is 1 for a match to the intended emotion and 0 otherwise. |
| `grid_trials.csv` | 32,400 rows keyed by participant and stimulus. `valence` and `arousal` are the final continuous Affect Grid coordinates, each on a 1–9 scale. |

Join trials on both `participant_id` and `stimulus_id` starting from the grid table with a left join. Practice, attention checks and an earlier duplicate label response were omitted. The missing S label has no row. Trial files are sorted by release key. Use the behavior tables below to recover presentation order. Participant codes preserve the within-group sort order used for reproducible partitions.

### Individual differences and response behavior

Run `python reproduce.py individual` to recompute 39 reference tables using [ratings](../data/ratings/) and [individual analysis data](../data/individual/). The full fits can take several minutes. The local personality group results include 45 single-reader estimates omitted from GitHub.

- `scores.csv` has one row per participant. Extraversion, agreeableness, conscientiousness, emotional stability and openness are TIPI-J scores from 1 to 7 in half steps. Scores below 4 and above 4 define low and high groups. Exactly 4 is neutral. Each trait averages a directly keyed item with eight minus the paired item. The direct and reversed item pairs in this order are (1,6), (7,2), (3,8), (9,4) and (5,10). Continuous moderators use sample standard deviations across all 180 people.
- Affective, cognitive and associative empathy are four-item means on 0–4 scales. `state_empathy_total` averages 12 items. `alexithymia_total` sums 24 items on 1–7 scales, giving 24–168. `momentary_valence` and `momentary_arousal` are baseline ratings on 1–9 scales.
- `label_behavior.csv` and `grid_behavior.csv` use the same two keys as the ratings. `trial_order` is zero-based with gaps for attention checks. `response_mode_index` is 0 for the first response and 1 for the second. `rt_ms` is recorded in milliseconds. The timing analyses retain 1–240,000 ms inclusive.
- `choice_clicks` counts emotion-button clicks. `answer_changes` counts changes between consecutive selections. `grid_clicks` counts grid clicks and `extra_grid_clicks` counts clicks after the first, with a minimum of zero.
- [single_trait.csv](../data/individual/single_trait.csv) and [full_profile.csv](../data/individual/full_profile.csv) contain 1,800 extra 100-count forecasts each, keyed by prompt task and stimulus. Each task names a trait and pole or a five-trait profile. Each `task` matches a filename in [prompts/personality/](../prompts/personality/) with a `.txt` extension. The baseline uses the generic GPT-5.5 (100) D rows.

## Movement descriptions

[motion.csv](../data/descriptions/motion.csv) contains one `description_en` and one `description_ja` per `stimulus_id`. D and SD use the same versions. Join with [stimuli.csv](../data/stimuli.csv) to retrieve the neutralized scenarios. Run `python -m analysis.materials --cues` to reproduce the temporal cue counts in Supplementary Methods 1 or see the [prompt guide](../prompts/README.md) to inspect the English text in context.
