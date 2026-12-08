# Experiment 52: Pairwise Relative Temporal-ID Intervention

This experiment tests whether event-position-dependent temporal-ID directions
causally change RealDESED before/after predictions. The supported entrypoint is:

```bash
python experiments/experiment_52_intervention/run_before_after_intervention.py \
  --model af3 \
  --intervention-layer 16 \
  --alpha 1.0
```


## Summary of the Results

<img src="plots/paper/intervention_probability_shift_boxplots_three_models_control.png">

**Update:** The gray box plots (the ones right of the colored bars) show the control group.

*x-axis*: Blue bars correspond to forward steering of the query event. Orange bars to backward steering of the query event. Before (B) and After (A) denote groups which were predicted as before/after prior to the steering intervention.

*y-axis*: The box plots shows the probability mass shift toward the intended direction (that is, "after" for forward steering and "before" for backward steering).

*Interpretation*: The figure shows that steering shifts the probability mass toward the intended relation  across all three models: forward steering increases p(after), whereas backward steering increases p(before). Examples already aligned with the intervention—predicted as “after” be fore forward steering or “before” before backward steering—show only moderate probability shifts, as their predictions are often already saturated. The control group shows that random-direction steering does not produce strong probability shift toward the intended direction.


Additional results for different alpha values are available in folder `plots/probability_mass_change`. Files names including `query_to_end` correspond to forward steering, and files named `query_to_beginning` correspond to backward steering. The control group is labeled with `_control` in the filename.

## Experimental Setup Details

We construct the temporal IDs for the steering experiments using the activations from experiment 41.
The control experiments use a random direction instead of the learned temporal IDs.

For each RealDESED pair, the model is prompted with:

```text
Does <query event> occur before or after <reference event>?
```

and teacher-forced with:

```text
<query event> occurs
```

The script scores next-token probabilities for `" before"` and `" after"`.

The default relative intervention interpolates the synthetic temporal-ID table on
the relative-time axis. For an event at relative time `r_event`:

```text
tau_event = tau(r_event)
direction = tau_target - tau_event
```

The script runs two query-token interventions from the same baseline:

```text
query_to_end
query_to_beginning
```

Query edits target `part2` and `part10`. The edit is applied at the requested
decoder layer as:

```text
hidden_state <- hidden_state + alpha * mean_norm(selected_hidden_states) * direction
```

By default `tau_beginning` is `3.75 / 30` and `tau_end` is `26.25 / 30`.

### Random-direction control

```bash
python experiments/experiment_52_intervention/run_before_after_intervention_control.py \
  --model af-next --intervention-layer 16 --alpha 0.5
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

The configured RealDESED sample size is 1,000 examples with `split=all`,
`min_event_duration_sec=2.5`, `max_event_duration_sec=5.5`, `min_gap_sec=1.0`,
`max_audio_length_sec=30.0`, and `footsteps` excluded. The table below reports
the aligned examples used by the selected query-only paper runs; these counts
come from the existing query intervention outputs and do not require rerunning
the extraction scripts.

| Model | Layer | Alpha | Aligned pairwise examples per direction | Baseline before examples | Baseline after examples | Plotted direction-example rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AF-next | 16 | 0.5 | 133 | 86 | 47 | 266 |
| MOSS-audio | 18 | 0.75 | 133 | 77 | 56 | 266 |
| Qwen3-omni | 24 | 1.25 | 133 | 65 | 68 | 266 |

## Outputs

Primary probability CSVs and metadata are written to:

```text
experiments/experiment_52_intervention/outputs/intervention/<model_slug>/
```

Derived CSV outputs are grouped by type:

```text
experiments/experiment_52_intervention/outputs/aligned/<model_slug>/
experiments/experiment_52_intervention/outputs/summary/<model_slug>/
```

Plot-side outputs are grouped by type:

```text
experiments/experiment_52_intervention/plots/probability_mass_change/<model_slug>/
```

Each intervention gets its own aligned CSV, summary CSV, and
probability-mass-change plot.
