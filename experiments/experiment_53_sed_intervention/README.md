# Experiment 53: Relative RealDESED Onset Temporal-ID Intervention

This experiment runs RealDESED single-event onset detection with event-relative
temporal-ID edits. The supported entrypoint is:

```bash
python experiments/experiment_53_sed_intervention/run_sed_intervention.py \
  --model moss-audio \
  --intervention-layer 18 \
  --alpha 1.0
```

## Summary of the Results

<img src="plots/paper/relative_temporal_id_endpoint_steering_onset_shift_control.png">

**Update:** The gray box plots (the ones right of the colored bars) show the control group.

*x-axis*: Blue bars correspond to forward steering of the query event. Orange bars to backward steering of the query event. Early (E) and Late (L) examples were predicted as starting in the first and second half of the
recording before the intervention.

*y-axis*: The box plots shows the prediction shift in seconds toward the intended direction (that is, toward the end for forward steering and toward the beginning for backward steering).

*Interpretation*: Steering does not induce a consistent timestep displacement. AF-Next, MOSS-Audio and Qwen3-Omni respond asymmetrically: forward steering has little effect, whereas backward steering can substantially shift late predictions. Qwen3-Omni and MOSS-Audio show a slight tendency for later onset predictions when steering forward. The control groups shows no prediction shifts, except for AF-Next backward steering, which shows a weak shift toward the end for backward steering. This could be a result of AF-Next's strong bias towards predicting 0s onsets.

### Experimental Setup Details

We construct the temporal IDs for the steering experiments using the activations from experiment 41.
The control experiments use a random direction instead of the learned temporal IDs.

For each RealDESED example, the model is prompted with:

```text
Identify the onset time in seconds.
Do not output anything else. The onset time of {target} is:
```



### Random-direction control

```bash
python experiments/experiment_53_sed_intervention/run_sed_intervention_control.py \
  --model moss-audio --intervention-layer 18 --alpha 0.5 --target end
```

The control samples one Gaussian unit vector per run and uses opposite signs for
the beginning and end targets. It uses the learned temporal IDs to match the
original steering magnitude for each example and target. The `--control-seed`
defaults to 0 and is independent of the dataset seed. Reuse it across alpha
values to hold the random direction fixed.

The runner writes CSVs and probability-mass-change figures to the existing model
folders, with `_control` before the file extension. Nonzero seeds add
`_seed<N>` before `_control` so runs can coexist.

### RealDESED Example Counts

The configured RealDESED onset sample size is 1,000 examples with `split=all`,
`min_event_duration_sec=2.5`, `max_event_duration_sec=5.5`,
`max_overlap_fraction=0.1`, `max_audio_length_sec=30.0`, and `footsteps`
excluded. The table below reports the aligned examples used by the selected
paper runs in
`outputs/paper/relative_temporal_id_endpoint_steering_onset_shift_per_box_stats.csv`;
these counts come from the existing outputs and do not require rerunning the
extraction scripts.

| Model | Layer | Alpha | Aligned onset examples per target | Baseline early examples | Baseline late examples |
| --- | ---: | ---: | ---: | ---: | ---: |
| AF-Next | 16 | 1.0 | 998 | 803 | 195 |
| MOSS-Audio | 18 | 0.5 | 998 | 663 | 335 |
| Qwen3-Omni | 24 | 1.0 | 998 | 641 | 357 |

### Outputs

Primary prediction CSVs and metadata are written to:

```text
experiments/experiment_53_sed_intervention/outputs/intervention/<model_slug>/
```

Derived CSV outputs are grouped by type:

```text
experiments/experiment_53_sed_intervention/outputs/aligned/<model_slug>/
experiments/experiment_53_sed_intervention/outputs/summary/<model_slug>/
```

Plot-side outputs are grouped by type:

```text
experiments/experiment_53_sed_intervention/plots/prediction_delta/<model_slug>/
experiments/experiment_53_sed_intervention/plots/predicted_onset_scatter/<model_slug>/
```
