# Elicitation templates

These are the shared generic templates before substituting the label order and item fields. They are study materials. The [offline prompt viewer](../analysis/materials.py) prints the request text for a single input without contacting a provider.

| Condition | 36 choices | 100 choices, GPT-5.5 only |
|---|---|---|
| S | [Scenario](perceive_from_given_scenario_36.txt) | [Scenario](perceive_from_given_scenario.txt) |
| D | [Description](perceive_from_given_motion_36.txt) | [Description](perceive_from_given_motion.txt) |
| SD | [Scenario and description](perceive_from_given_scenario_and_motion_36.txt) | [Scenario and description](perceive_from_given_scenario_and_motion.txt) |
| V and SV | [Visual evidence](perceive_from_visualized_motion.txt) | None |

Run from the package root.

```sh
python -m analysis.materials --task S --id 8a91000e
python -m analysis.materials --task SD --id 8a91000e
python -m analysis.materials --task SV --frames
```

The 100-choice series came from multiple batches. For 432 of the 540 requests, the final rule permitted quoted commas in the interpretation. The 144 SD prompts in those batches listed the description before the scenario. The viewer restores both the field order and wording using `quoted_commas` in the forecast table. The other 108 requests used the listed templates unchanged.

The visual command displays only the text that accompanies the images. D and SD use [motion.csv](../data/descriptions/motion.csv). Inputs include an opaque identifier and the designated evidence. The prompt viewer omits the target emotion and all observed responses.

Five models received visual inputs. GPT-6.2 Astra, Muse-Glimmer 30B and Gemma 4 31B received ordered PNG frames at four frames per second. Gemini 3.8 Flash and Gemini 4 Neon received videos with that requested sampling rate. See [model settings](../results/supplementary_data_2/audit/settings.csv).

The accepted data include validation and recovery. The templates here describe initial requests. For 26 Gemma 3 responses the recovery instruction requested one JSON object with the input ID, a 36-element list of labels and a short interpretation. The published forecasts tally those labels.

## Personality prompts

The [20 personality templates](personality/) use English movement descriptions and request 100 choices. Model H4 compares them with the generic GPT-5.5 description forecasts. The ten [single-trait tasks](../data/individual/single_trait.csv) specify a high or low level of one trait. The ten [full-profile tasks](../data/individual/full_profile.csv) specify all five traits. For each row, open `personality/<task>.txt` using the value in the `task` column and look up the English description by `stimulus_id`.
