# On Temporal Binding in Large Audio-Language Models

> [!NOTE]
> **Updates on December 8, 2026:**
>
> We thank the reviewers for their feedback and we have made the following changes in this repository:
>
> - Added baseline results to Figure 2 to indicate the random baseline performance for position decoding (experiment 3.2); the updated figure can be found [here](experiments/experiment_32_decode_coarse_position/plots/paper/event_midpoint_all_classes_mae_all_models_three_estimators_wide.png).
> - Added control steering experiments and corresponding results to Figure 4 and 5; detailed descriptions and the resulting updated figures can be found in the README files of [experiments 5.2](experiments/experiment_52_intervention/README.md) and [experiment 5.3.](experiments/experiment_53_sed_intervention/README.md).
> - Further highlight that the requested Dose-response results for a range of different steering strengths (alpha $\in \{ 0.25, 0.5, 0.75, 1.0 \}$) are available in the `plots/probability_mass_change` folder of experiments 5.2 and 5.3.

This repository contains code, experiment scripts, saved outputs,
plots, run configurations and additional visualization for our ICASSP 2027 submission ["On Termporal Binding in Large Audio-Language Models"](https://arxiv.org/pdf/2609.34806).

## Experiments

Each experiment directory contains its own `README.md` with run commands,
method details, and results. The experiments are organized by the sections of the paper:

### Temporal Information Binding (Section 3)
- [`experiments/experiment_31_ordering_intervention/`](experiments/experiment_31_ordering_intervention/):
  synthetic two-event before/after ordering intervention with token-group and
  layer sweeps.
- [`experiments/experiment_32_decode_coarse_position/`](experiments/experiment_32_decode_coarse_position/):
  activation capture and layer-wise decoding of coarse event position from
  synthetic 30-second two-event recordings.

### Geometry of Event-Bound Temporal Encoding (Section 4)
- [`experiments/experiment_41_temporal_IDs/`](experiments/experiment_41_temporal_IDs/):
  fixed-length synthetic activation capture and temporal-ID analysis, including
  PCA projections and paper figures.
- [`experiments/experiment_42_relative_time/`](experiments/experiment_42_relative_time/):
  RealDESED relative-time activation analysis with variable 15-30 second input
  windows and synthetic temporal-ID references.

### Steering Experiments (Section 5)
- [`experiments/experiment_52_intervention/`](experiments/experiment_52_intervention/):
  pairwise RealDESED before/after temporal-ID interventions using query-token
  edits.
- [`experiments/experiment_53_sed_intervention/`](experiments/experiment_53_sed_intervention/):
  RealDESED onset prediction interventions with event-relative temporal-ID
  steering.

## Repository Layout

- `audio_lm_interfaces/`: shared interfaces for the supported audio language
  models.
- `dataset/`: dataset loaders and utilities for ESC-50,  background ambience from 
Freesound, synthetic sound event detection, and RealDESED.
- `experiments/`: experiment-specific scripts, READMEs, outputs, and plots.
- `environment.yml`, `environment-moss.yml`, `environment-qwen3-omni.yml`:
  conda environments for the main setup and model-specific dependencies.
