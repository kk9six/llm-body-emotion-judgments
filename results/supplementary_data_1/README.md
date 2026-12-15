# Supplementary Data 1

Each file uses UTF-8 CSV. Empty fields mean unavailable or inapplicable. Unless indicated, proportions run from zero to one. JSD is base-2 Jensen–Shannon divergence. Rank agreement is Spearman correlation over 12 labels, with average ranks for ties.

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

## Human results

- release/recognition_by_condition gives observed accuracy, participant-based 95% t intervals and pooled macro-F1. The four movement conditions form the factorial comparison.
- audit/allocation and audit/poles describe the realized allocation settings and personality quotas.
- human/h1_h3 files give conditional logit coefficients and ratios, tests, marginal predictions and probability differences. human/interaction gives the difference in differences in probability units. factorial_sensitivity adjusts for personality or omits each performer.
- human/centered and human/reference report alternative parameterizations of the same H4 model. The main analysis uses centered coding. Final columns identify the adjustment family. covariance_check evaluates uncorrected two-way covariance blocks and participant-only clustering. Indefinite blocks have no uncorrected test.
- human/h5 and h6 files distinguish total-score tests, three subscale analyses and exploratory emotion-specific accuracy models. Simple slope probabilities apply to logit coefficients. Probability changes are marginalized over fitted random intercepts.
- human/associations contains additive models. The correct outcome uses log odds. Exponentiate its estimate and bounds to obtain odds ratios. Selected emotion uses joint 11-df tests. Baseline affect results are exploratory.
- human/h7_uncertainty_models gives full-unit log slopes and ratios. Convert a coefficient b to percent change per 0.10 normalized entropy using 100 times (exp(0.10 b) minus 1). The primary reference excludes the respondent within their condition. The pooled reference also excludes the respondent and combines presentation conditions.
- human/diagnostics, count_diagnostics, timing_sensitivity and the moderator-specific diagnostics supply convergence information, conditional dispersion checks and response-time checks.

The wording and cue exclusions in `sensitivity/` repeat the human factorial contrasts after removing 18 or two items, respectively.
