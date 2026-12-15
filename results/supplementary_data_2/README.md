# Supplementary Data 2

Each file uses UTF-8 CSV. Empty fields mean unavailable or inapplicable. Unless indicated, proportions run from zero to one. JSD is base-2 Jensen–Shannon divergence. Rank agreement is Spearman correlation over 12 labels, with average ranks for ties. The unit for each prediction is one saved vector. Model rows marked GPT-5.5 (100) are the generic count sensitivity only. All primary predictions use 36.

## Information conditions

| Code | Meaning |
|---|---|
| S | Scenario alone |
| D | Movement description |
| V | Animation or model visual input |
| SD | Scenario and description |
| SV | Scenario and visual input |
| DV, SDSV | Text prediction compared with viewers without or with the scenario |
| matched | Equal-weight mean over S, D and SD |

## Model results

- audit/settings identifies the saved configuration for each run. A missing temperature denotes no explicit temperature override. An empty metadata field does not establish the service's default. Retry counts by condition appear in alignment/intended.
- alignment/summaries reports condition means and pointwise paired item bootstrap intervals. For correlations n counts defined item and condition pairs. Modal is tie-inclusive and fractional gives the probability of agreement between two independently and uniformly selected modes.
- alignment/hypotheses contains signed advantages, raw randomization probabilities and Holm-adjusted values. H1 compares matched text against shuffling. Baseline, null_low and null_high summarize random pairing. H1 low and high bound conditional_gain, calculated against all possible reference items within condition. Estimate uses the simulated null mean. For other contrasts, low and high bound estimate. H2a is D minus DV, H2b is SD minus SDSV, H3 is SD minus D, attenuation is H2a minus H2b. Visual compares V with DV and Visual_S compares SV with SDSV. Signs for JSD are reversed so positive always favors the first term. The primary family includes H1, H2a, H2b and H3 across 12 models and the two primary measures. Additional two-sided families are identified separately. Modal scores and 100-count results are secondary and carry no primary adjustment.
- alignment/model_pairs gives pooled comparisons with positive values favoring the first model. Family sizes are 132 for text and 20 for visual inputs. Resampling pairs the same item across all included conditions. The text correlations require defined predictions for both models within each condition.
- alignment/intended gives item-level modal accuracy aggregated by condition, tied and uniform inputs, mean target probability and macro-F1. Human modes are group predictions. Retried counts affected items, retries counts additional attempts, and votes counts responses recovered using a structured list. alignment/confusions contains fractional modal counts by intended category, summing to 15 per row.
- sensitivity/count_contrasts gives 36 minus 100 for generic GPT-5.5. In matched and single-condition rows positive JSD favors 100. Contrast rows compare signed advantages. count_similarity compares the two predictions directly.
- sensitivity/splits summarizes 1,000 complementary participant partitions per condition. Positive advantage favors a model over the other human half when both predict the same reference half. Percentiles describe variability over partitions.
- sensitivity/participant_item_bootstrap gives the mean and percentiles across 1,000 crossed resamples. Participants rows summarize unmodeled differences in recognition probabilities. scenario_clusters resamples unique scenario strings separately by language. human_convergence compares human D with V and SD with SV. Positive change means greater correspondence with context.
- sensitivity/concentration reports each source's paired change from D to SD in normalized entropy and maximum label share. These are exploratory, unadjusted intervals.
- sensitivity/robustness uses first-attempt success for the model and conditions in each contrast, common exclusions of alternate-format rows, common defined ranks, an alternative zero convention for undefined ranks, separate performer omissions and two wording checks. Single-condition values are raw scores. Contrasts are signed as in hypotheses. wording_factorial and cues_factorial are corresponding human analyses.
- sensitivity/precision repeats the 72 primary sign-flip tests with 500,000 draws while retaining the original H1 probabilities. archive_comparison records numerical differences for exact reruns of the archived GPT-5.5 procedures.

No individual response rows, free-text responses, prompts or study identifiers are required to read these summaries. No model generation was performed in this analysis.

## Model coverage

All 12 models have 540 text forecasts. GPT-6.2 Astra, Gemini 3.8 Flash, Gemini 4 Neon, Muse-Glimmer 30B and Gemma 4 31B each have 360 additional visual forecasts. The 8,280 primary inputs exclude the separate 100-count experiment. The modality family contains 20 comparisons across five models, two contexts and two measures. Negative estimates favor descriptions.

## GPT-5.5 personality prompts for model H4

Supplementary Note 4 and Supplementary Table 11 use 100-count GPT-5.5 predictions for movement descriptions alone. This experiment reuses the generic D forecasts in the count-sensitivity analysis and adds 1,800 single-trait and 1,800 full-profile forecasts. Its inferential families are separate from H1–H3. The model was gpt-5.5-2026-04-23. The seed was 20260902.

- **personality/aggregate.csv** contains 12 estimates. Within each movement the comparison gives the ten groups equal weight. Averages, intervals and one-sided probabilities are then computed over 180 movements. The four comparisons use three metrics each. Table 11 shows the six comparisons of a conditioned forecast with the generic forecast.
- **personality/groups.csv** contains 75 estimates for groups with at least two readers. The full analysis generates 120 estimates locally using the [OSF participant data](../../docs/access.md). Ten single-trait groups were compared with the generic prompt. In each of ten exact-profile groups the full prompt was compared with the generic prompt and with the mean of five corresponding single-trait scores. The score mean was also compared with the generic prompt. Profile codes A–J identify the same groups across comparisons. The [personality templates](../../prompts/personality/) specify the trait combinations, and scores in the OSF archive determine membership among description readers. Five groups contain one reader. All metrics use identical readers for both sides of a contrast.
- **first_mean** and **second_mean** follow first_label and second_label. The field single_mean averages five scores computed against the same exact-profile reference. Advantage is first minus second for Spearman correlation and tie-inclusive modal agreement, and second minus first for JSD. Positive values favor the first forecast.
- **ci_low** and **ci_high** give pointwise 95% limits over 20,000 paired item bootstrap samples. **p_one_sided** tests improvement with 20,000 paired sign flips. **p_holm** adjusts the ten group tests separately within each contrast and measure. Aggregate probabilities are unadjusted. These summaries omit membership keys and individual responses.
