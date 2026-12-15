# Movement descriptions

[motion.csv](motion.csv) contains 180 pairs of descriptions. Join to [stimuli.csv](../stimuli.csv) on `stimulus_id` to pair each movement with its neutralized scenario. Models received `description_en` and participants read `description_ja`. Both the description-only condition (D) and the scenario-plus-description condition (SD) used these texts.

From the repository root, print an example SD prompt and calculate temporal cue counts for Supplementary Methods 1.

```sh
python -m analysis.materials --task SD --id 8a91000e
python -m analysis.materials --cues
```

See the [prompt guide](../../prompts/README.md) for the templates and the visual conditions.
