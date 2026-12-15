# Supplementary Data 4

The file panels.csv reports the annotation experiment in Supplementary Note 7, Supplementary Table 20 and Fig. 7a,b. All rows use 180 items and 1,000 repeated partitions. In every partition, the same n people label all items and a disjoint group of 18 supplies the test responses. The same observers can occur in different partitions.

- **reference** denotes the human presentation condition. **source** denotes model input. D and V denote a description and an animation. SD and SV add a scenario. Matched rows share the same code. D to V and SD to SV use a text forecast for viewers.
- **model** is the named model, Panel for the raw proportions or Smoothing for the same panel's frequencies on the other 179 items. Weight is 0 for the raw panel, only for a standalone forecast and 1, 3 or 6 for the number of equivalent observations added. The article emphasizes 3. Standalone losses repeat by n to permit paired comparisons.
- **loss** is the mean multiclass Brier score over held-out responses or base-2 Jensen–Shannon divergence from the held-out histogram. Lower is better. The gain columns give comparator loss minus the row's loss. Positive values favor the row. Panel, smooth and model refer to the raw panel, matched-weight smoothing and forecast alone. Empty fields denote comparisons that do not apply.
- **low and high** give pointwise 95% intervals over 20,000 item bootstraps after averaging differences over partitions. Split limits are the central 95% of differences across partitions after averaging over items. They describe panel composition variability.

For the reported 34 comparisons per panel size, select matched named models at weight 3 and one metric. These comparisons share data. They do not represent 34 independent trials.
