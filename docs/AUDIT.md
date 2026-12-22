# Beyond the Canopy evaluation and limitations

All learned components start from random weights. Results below are tied to the data and splits described for each run.

## 1. Baseline and implementation

Download and inventory scripts with CRC checks; NumPy baselines (one 48-unit hidden layer, masked-feature
reconstruction, then a classifier) on handcrafted spectral or HOG features. Development splits only, no test set.

| PS requirement | Before | Now (where) |
|---|---|---|
| A. Heterogeneous ingestion | Downloaders for audio, images, ecology | Same, plus one shared feature cache (`canopy/common.py`) |
| A. Missing values, duplicates, inconsistent annotations | `????` codes skipped | `canopy/data/audit.py` -> `datasets/QUALITY.md`: 35 duplicate rows and 761 zero-length point annotations found. Duplicates are dropped; point marks are widened to 0.5 s instead of being silently lost. In-progress files are never read. |
| A. Biological features | 32-band spectral averages, HOG | 64-band log-mel CNN embeddings learned from scratch |
| A. Integration across sources | None | WGH annotations + ESC noise + GBIF + weather + activity prior joined per window (`analysis/run.py`) |
| B. Known species from calls and images | 4 birds (audio MLP), whole-frame image MLP | Audio CNN: all species with at least 30 training windows. Image CNN per collection. |
| B. Overlapping calls, multiple animals | Sigmoid outputs only | Multi-label heads; overlaps reported as `a + b`. Images: `canopy/train/detector.py`, a class-agnostic animal detector trained from scratch (centre heatmap plus box size). It finds each animal, and each box is classified on its own by the collection's image model (`AnimalDetector` in `analysis/predict.py`). It is weak; see section 2. |
| B. Noise vs signal | One 'environment' output | `noise` + `biophony` heads; real noise mixed into calls at -5 to 15 dB during training |
| B. Low-quality, blurred, obstructed | None | Blur, occlusion, greyscale and colour augmentation; blur, dark and low-contrast flags feed the decision |
| C. Combine modalities, conflicts, missing modality | None | `analysis/fusion.py`: reliability-weighted late vote, conflict margin, abstaining modalities. Demonstrated on the genuinely paired Jorhat clip. |
| C. Ecological plausibility | None | `analysis/ecology.py`: effort-adjusted hour activity (training split only), GBIF regional records, daily rain |
| D. Self-supervised representations | Masked feature reconstruction | SimCLR-style contrastive stage on training-split windows and images before supervision |
| D. Cluster unfamiliar observations; biology vs artefacts | None | HDBSCAN on our embeddings, with artefact flags (noise-dominated, low contrast, single burst) and truth purity for evaluation |
| E. Four-way open-set decision | None | `analysis/openset.py`: known / potentially unfamiliar / noise / ambiguous, kNN novelty against the training bank, thresholds from validation only |
| E. Never force unknowns into known classes | Argmax / 0.5 | Whole species held out (`barfly1`, `grejun2`, `lblwar1`; image classes `deer`, `silver_pheasant`) and measured |
| F. Confidence, explanations, priorities | None | Every row carries scores, a written reason and its 3 nearest training references; priority 0-100 with reasons |
| 5. Interactive dashboard | None | `app/dashboard.py` (8 tabs, including live upload) |
| 6. Evaluation | Dev split, tiny | Grouped train/val/test. Test metrics: macro-F1, AP, unknown AUROC and recall at 5% FPR, noise rejection, decision-by-truth matrix |

## 2. Measured results (GPU run, 2026-12-21; held-out test splits, from `models/*.json`)

Everything was trained from random weights on the RTX 4050. Audio took 470 s; each image model took about 80 s.

**Audio** (57 WGH recordings at training time, split by site-day; 7,141 supervised and 10,781 SSL windows)

| Metric | Value |
|---|---|
| F1 / AP, Gray-headed Canary-Flycatcher (2,241 test windows) | 0.84 / 0.93 |
| F1 / AP, Red-whiskered Bulbul (1,517) | 0.79 / 0.88 |
| F1 / AP, Kerala Laughingthrush (161) | 0.52 / 0.61 |
| F1, Indian Scimitar Babbler (8) | 0.01 (too few examples) |
| Macro-F1, known species | 0.54 |
| Unseen ESC noise decided "noise" | 93% |
| Real calls wrongly decided "noise" | 1.2% |
| Unknown species: novelty AUROC / recall at 5% FPR | 0.74 / 0.15 |
| Held-out species *not* forced into a known class | 12% (**weak**: 88% still labelled known) |

The novelty score was chosen on validation only (`canopy/analysis/novelty_val.py`): class-conditional kNN × uncertainty scored 0.88 against 0.77 for global kNN.

**Images** (camera or observer split; tiny test sets)

| Collection | Test images | Accuracy | Macro-F1 | Unknown AUROC | Empty rejected |
|---|---|---|---|---|---|
| Caltech (US) | 128 | 0.30 (chance 0.20) | 0.30 | 0.65 | 0% |
| SWG (Annamites) | 43 | 0.38 (chance 0.25) | 0.33 | 0.64 | 30% |
| iNaturalist (Indian birds) | 24 | 0.46 (chance 0.17) | 0.50 | 0.77 | n/a |

**Animal detector** (`models/detector.*`; trained 2026-12-21 in 245 s from random weights, 150 epochs). It uses the image models' camera splits. Inputs are 267 training frames (Caltech + SWG, 210 boxes, including empty frames as negatives). Held-out species and Caltech animal frames without box annotations are excluded. The score threshold (0.25) was chosen for F1 on validation. A 400-epoch variant scored lower on validation (AP50 0.14 vs 0.16, 39% vs 17% false boxes on empty frames), so it was discarded.

| Test set (IoU 0.5) | Frames / boxes | AP50 | Precision | Recall | Exact animal count | Empty frames with a false box |
|---|---|---|---|---|---|---|
| Caltech, known species | 78 / 67 | 0.34 | 0.51 | 0.31 | 0.39 | 27% of 11 |
| SWG, known species | 32 / 26 | 0.09 | 0.10 | 0.04 | 0.44 | 10% of 10 |
| Held-out species (deer, silver pheasant) | 15 / 19 | 0.24 | 0.80 | 0.21 | 0.20 | n/a |

Only 3 known-species test frames hold several animals (exact count 1 of 3). The detector does localise animals it never saw (held-out recall 0.21, similar to known species), but at about 300 frames it misses most animals. Counts from it are indicative, not a census.

**Fusion** (MammAlps official test split, 28 synchronised clips; majority baseline 36%)

| Setting | Accuracy |
|---|---|
| Audio only / video only | 61% / 39% |
| Fused | 54% |
| Fused, audio missing | 39% |
| Fused, video missing | 61% |

Fusion is *worse* than audio alone here. The video model's reliability weight came from only 15 validation clips covering 2 classes (validation accuracy 0.8, test 0.39). The Jorhat clip gives audio *rewbul* 0.99 (matching the source label) and image *grewar3* 0.53, so the conflict is reported as ambiguous instead of guessed.

**Pattern discovery** (83,770 analysed windows): 10 clusters, 4 not flagged as artefacts, weighted truth purity 0.59. Cluster 4 is mostly Square-tailed Bulbul, a species *outside* the known set, recurring across 12 recordings. One cluster stays large (5,070 windows). The rerun at 14:50, over 266,778 windows after more recordings arrived, gives 9 clusters, 4 not artefacts and weighted purity 0.37. One cluster now holds 7,669 windows across 223 recordings (mostly rewbul, a known species), so HDBSCAN settings need retuning for the larger set.

**Audio candidate `audio_cnn_v2`** (trained 2026-12-21 11:30–13:47, 8,199 s on the RTX 4050, random init, seed 2026, the same hyperparameters as `audio_cnn`). It uses 485 frozen WGH recordings (`models/audio_cnn_v2-inputs.csv`, 0 rejected) over 45 sites, on the pinned split (site-day, salt 1): train 293, val 54, test 138 recordings. All 57 original files keep their split, which the trainer asserts. It learns 34 classes from 19,424 supervised and 79,229 SSL windows.

Paired comparison on identical windows (`python -m canopy.analysis.compare_audio`; full tables in `models/audio_cnn_v2-compare.md`). The 5 shared classes and the held-out definition come from the old model:

| Metric | A: original 27 test rec. old / new | B: expanded 138 test rec. old / new |
|---|---|---|
| Known macro-F1 (5 shared classes) | 0.541 / 0.551 | 0.411 / **0.455** |
| Macro-F1 change, 95% recording bootstrap | +0.007 (−0.019 to +0.034) | **+0.046 (+0.009 to +0.084)** |
| ESC noise decided "noise" | 0.930 / 0.905 | 0.961 / 0.926 |
| Known calls wrongly "noise" | 0.012 / 0.006 | 0.025 / 0.005 |
| Known calls flagged unfamiliar (false alarm) | 0.001 / 0.001 | 0.008 / 0.000 |
| Held-out-only windows flagged "potentially unfamiliar" | 0.007 / **0.000** | 0.032 / **0.002** |
| Held-out + mixed (the old 3/522 rule) | 0.006 / 0.002 | 0.026 / 0.002 |
| Held-out not forced into a known class | 0.207 / 0.095 | 0.328 / 0.116 |
| Unknown AUROC (held-out vs known novelty) | 0.815 / 0.729 | 0.829 / 0.752 |

Mixed windows (a held-out species plus a known call; 228 in A, 242 in B) are decided "known" 0.99 old / 0.96 new; the rest go to "ambiguous". In B, 957 of 1,010 held-out windows contain only held-out species, so v2's extra classes explain little of its "known" answers.

**Verdict: keep `audio_cnn` live.** v2 is significantly better at known-species classification on the expanded test set and rejects fewer real calls as noise. But it regresses on the open-set goal: unfamiliar flagging drops to about 0, unknown AUROC falls by about 0.08, and noise rejection falls by about 3.5 points. With 34 trained classes, held-out birds land near some trained class's references, and the 95th-percentile validation novelty limit then flags almost nothing. Neither model meets a useful unfamiliar-recall level. The old figure of 3/522 is 0.6%.

## 3. Known limitations (honest list)

- Splits are by site-day, so the same 45 sites appear in train and test on different days, and site-level generalisation is still untested. `audio_cnn` was trained on 57 recordings from site 001. Without `--split-from`, the audio trainer would re-choose its salt and move 29 of those 57 files (fixed: pin the split and freeze the inputs).
- ESC-50 has 2 Freesound sources (209698, 234879) in both fold 4 and fold 5. `audio_cnn` used both copies (a val/test overlap). The trainer now keeps the test copy only, and `audio_cnn_v2` follows this.
- Open-set recognition is the weakest part: unseen birds usually trigger a known-species head. More training days and outlier exposure are the next levers.
- The animal detector is trained on about 300 frames and has recall of only 0.2 to 0.3; SWG animals at 256 px are often under 25 px. Caltech boxes (`caltech/boxes.json`) are now used by `items()`, but the live `image_caltech` model was trained before this and has not been retrained.
- WorldCover habitat is now used (`canopy/analysis/habitat.py` reads single 1024 px DEFLATE tiles). Every WGH recording still shares one approximate coordinate (10.3 N, 77.2 E), so the habitat is an area-level context (5 km radius: 82% tree cover, 17% grassland), and only species with 3+ regional GBIF records get a habitat verdict (2 of the 5 audio classes).
- The camera models are near chance at camera-level splits, and Caltech empty-frame rejection is 0%.
- ESC was still downloading when `audio_cnn` trained, so it was tested on 285 ESC windows. The full fold 5 has 1,154; comparison set A keeps the 285.
- Ecology: GBIF covers the Nilgiris box while the recordings come from Kodaikanal/Valparai, and weather is modelled regional data. Habitat now comes from WorldCover around the approximate site.


## Open-set recalibration (canopy/analysis/recalibrate.py)

Validation showed that 55% of held-out-species windows were decided *noise* before the unfamiliar check ran: their animal-sound score sat around 0.2 while ESC-50 noise scored below 0.006. The cut-off was lowered from 0.2 to 0.05 by a rule fixed before scoring test (lowest grid value keeping validation noise rejection >= 95% and known false alarms < 10%). Test, scored once (138 recordings + ESC-50 fold 5): held-out flagged unfamiliar 0.032 -> 0.061; noise rejection 0.961 -> 0.920; known false alarms 0.008 -> 0.014; known F1 unchanged (0.411). Held-out kept out of known names stays 0.328: on test the classifier fires a known species for about two thirds of held-out windows, often plausibly a real background caller that the annotations do not list. Alternatives tried on validation and rejected: energy and 1 - max p scores (no change once the classifier gate is applied), Mahalanobis and relative kNN distances (worse), a larger 11,699-window reference bank (worse; multi-species windows blur the references), and a logistic "unfamiliar vs known" head trained on other train-split species (AUROC 0.75 on held-out, no better). Full tables: `models/audio_cnn-openset.md`.

## Duplicate recordings across WGH site numbers (canopy/data/duplicates.py)

Some WGH recordings are published twice with different site numbers (for example `WGH_0364_007_20200307_090000.flac` and `WGH_0835_032_20200307_090000.flac`: decoded audio correlation 0.999996, different bytes). Candidates share the date and start time in the file name and count as duplicates when their first-60 s log-mel correlates above 0.99: 141 pairs among 1,135 local recordings, 67 of them split across train/val/test by the site-day split. Effect on measured results: `audio_cnn` (live) trained on 29 recordings, none of them a copy of a val or test recording, so its numbers and the recalibration test stand. `audio_cnn_v2` (not live) has 1 test and 2 validation recordings whose copy it trained on. The analysis now skips the second copy, which had doubled items in the review queue and inflated "repeats across recordings". Retraining must exclude the duplicates first.

## The Ghost Population (canopy/ghost, 2026-12-22)

Raw detections mislead in this data in three ways, measured on CAL truth: (1) firmware F2 (from W2; all of South, a third of Central and North) raises detections both when the species is present (audio .31 -> .34, camera .18 -> .25) and when it is absent (false alarms .04 -> .09); (2) recorders ran less over time (North 70% -> 33% of scheduled minutes, dead surveys 5% -> 19%); (3) noise, obstruction and rain rose. Result: South shows a fake increase, North a mostly fake decline, and Central a real decline that raw counts understate.

First model version divided by the overall base rate of presence to turn the survey classifier into evidence. Conditions such as noise differ between occupied and empty sites, so that counted them twice: CV presence AUROC 0.82, accuracy 0.73, below raw detections (0.74). Dividing by P(present | conditions alone) instead gave AUROC 0.967 and accuracy 0.903. Evidence weight chosen by CV log loss from {0.5, 0.7, 1, 1.3}: 1.0.

Limits: the 90% range for a region-species trend held the true change in 83% of CAL cases (target 90%), because sites are treated as independent and the model's own uncertainty is not carried; the model is cautious, calling 5 of 11 true declines with certainty (the rest mostly appear as "maybe a loss"); the greedy visit plan happens to match the exact one here; the data is synthetic and says nothing about real Western Ghats populations.

## Audio candidate `audio_cnn_v3`: retrained without duplicates (2026-12-21 23:38 to 2026-12-22 00:52, RTX 4050, random init)

Inputs: `models/audio_cnn_v3-inputs.csv`, 1,115 local WGH recordings, 125 rejected as the second copy of a duplicate pair (where one copy sat in val/test, that copy was kept), 990 used. Pinned split (`--split-from audio_cnn`): train 621, val 133, test 236 recordings; no duplicate pair has both copies in the run. 63 classes, 29,229 supervised and 156,586 SSL windows.

Recalibration on validation (`canopy.analysis.recalibrate --name audio_cnn_v3 --test-split audio_cnn_v3`): no grid cut-off reached 95% noise rejection (best 0.911), so the trainer's own 0.9 was kept. The first run of the script fell back to the lowest-ranked grid row instead (0.9 -> 0.2, test noise rejection 0.910 -> 0.896); the script now keeps the current cut-off when the rule fails.

Paired comparison on the same 236 test recordings + ESC-50 fold 5 (`models/audio_cnn_v3-compare.md`), each model with its own validated cut-off:

| measure | audio_cnn (live) | audio_cnn_v3 |
|---|---|---|
| known macro-F1 (5 shared classes) | 0.389 | 0.457 (+0.068, bootstrap 95% +0.032 to +0.113) |
| noise rejection | 0.920 | 0.910 |
| held-out species flagged potentially unfamiliar | 0.067 | 0.001 |
| held-out not forced into a known name | 0.334 | 0.121 |
| unknown AUROC (held-out vs known) | 0.837 | 0.734 |
| known calls flagged unfamiliar | 0.014 | 0.001 |

Decision: `audio_cnn` stays live. v3 is clearly better at naming species it knows, but almost never flags an unseen species and names two thirds of them as a known one, the same trade-off as v2, now with duplicates ruled out as the cause. With 63 classes, nearly every bird call lands close to some learned class. Next lever: an outlier-exposure or held-out-class objective during training, not more classes.
