# Models and evaluation

This directory contains evaluation reports and the recording lists used for the two expanded audio runs. Training creates the weights, reference banks and window-level split files locally. The deployed app uses the original audio CNN with recalibrated thresholds. See the [v3 comparison](audio_cnn_v3-compare.md) and [evaluation notes](../docs/AUDIT.md).

## Baseline checkpoints

All four initial networks were fitted in this project from random initialization with seed 2026. Each .npz contains its label order, training normalization, hidden parameters and classifier head. Each JSON stores actual development metrics and sample counts for that run. Each split CSV lists the input examples. Refreshing the dataset alone leaves the models unchanged. Retraining the same task replaces those three files.

| Model | Task | Main limitation |
|---|---|---|
| audio | Multi-label scores for four birds and environmental sound | Six initial recordings share the same site and date. Window counts exaggerate the independent sample size. |
| presence | Empty versus animal | Few empty frames. Uses the Caltech photographs, including the six starter images. |
| caltech | Whole-frame category classification | Includes categories only after three images have arrived. This model does not find boxes. |
| inaturalist | Six Indian bird species from field photos | Very limited training examples per species. Observer and habitat biases are likely. |

These checkpoints test the training pipeline. Their validation sets are tiny and no independent test results are available. The scripts do not yet implement reliable open-set detection, multi-animal localization or a working end-to-end dashboard. The paired MammAlps clips are available separately for integration tests. They were not used to train these classifiers.

## CNN models (PyTorch, random initialisation, trained in this project)

| Files | Trained by | Task |
|---|---|---|
| `audio_cnn.*` | `python -m canopy.train.audio` | Contrastive SSL, then multi-label known species + `noise` + `biophony` on 2 s log-mel windows. Site-day split; held-out species for open-set testing. |
| `audio_cnn_v2.*` (candidate, not live) | `python -m canopy.train.audio --name audio_cnn_v2 --split-from audio_cnn --inputs models/audio_cnn_v2-inputs.csv` | The same recipe on 485 frozen WGH recordings and 34 classes, with the pinned split. `-inputs.csv` is the frozen recording list; `-compare.json/.md` compares it with `audio_cnn` on identical windows. It is better on known species (+0.046 macro-F1) but worse on open-set, so the dashboard keeps `audio_cnn`. See [evaluation notes](../docs/AUDIT.md). |
| `image_caltech.*`, `image_swg.*`, `image_inaturalist.*` | `python -m canopy.train.image <collection>` | Contrastive SSL, then one softmax per collection (`empty` = false trigger). Camera or observer split; one held-out class each for the camera collections. |
| `detector.*` | `python -m canopy.train.detector` | Class-agnostic animal boxes (centre heatmap at stride 4, 256 px input) on Caltech + SWG camera splits; held-out species excluded from training. Used by `analysis/run.py` and the dashboard to count animals and classify each one. |
| `mammalps.json`, `mammalps_audio.pt`, `mammalps_video.pt` | `python -m canopy.train.mammalps` | Paired audio and video clips on the official MammAlps splits, used to measure fusion and missing-modality behaviour. |

Each `.pt` holds the weights plus its config: classes, calibrated thresholds, seed, width and split rule. `*-bank.npz` holds the training embeddings used for novelty and nearest-example explanations. `*-split.csv` lists every input with its split and role. `*.json` holds learning curves, counts and test metrics. Retraining overwrites only that model's files.
