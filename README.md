# Beyond the Canopy

**Ooty Hacks 2026 · Mission 02**

Multimodal AI for Biodiversity Discovery & Unknown Species Recognition

[Open the field station](https://beyond-the-canopy-alpha.vercel.app/) · [Analyse a recording or photo](https://beyond-the-canopy-alpha.vercel.app/analyse) · [Explore the review queue](https://beyond-the-canopy-alpha.vercel.app/queue) · [See the results](https://beyond-the-canopy-alpha.vercel.app/models)

**A camera sees a bird. A microphone picks up a call. Did that bird make the sound?**

In a [field video from Jorhat, Assam](https://commons.wikimedia.org/wiki/File%3ARed-whiskered_bulbul_%28Pycnonotus_jocosus%29_in_Jorhat%2C_Assam_DSC_7193.webm), the visible bird is a Red-whiskered Bulbul. The sound model gave Bulbul a 99% score for seconds 3–6. In the frame at second 4, the photo model favoured Greenish Warbler at 53%. The [combined report](https://beyond-the-canopy-alpha.vercel.app/fusion) kept the result **ambiguous** because the final scores were only five percentage points apart. The caller remains unconfirmed.

That uncertainty is at the heart of the problem. Forest recordings contain overlapping calls, rain and animals that a classifier has never encountered. Cameras miss events. A system that always picks the closest familiar species can bury the most interesting observation in an ordinary-looking result.

Beyond the Canopy helps people decide **what deserves a second look, what evidence supports it and where to investigate next**.

- **Wildlife researchers and bioacousticians** can replay unfamiliar calls and compare their spectrograms across independent recordings.
- **Ecologists and conservation teams** can check whether a sighting fits local records, habitat and weather, and whether a change in survey effort could explain a decline.
- **Forest officers and survey teams** can use the ranked evidence to choose sites for a return visit and decide which observations need expert confirmation.

[Datasets](#datasets-and-sources) · [Adaption Labs](#how-we-used-adaption-labs) · [CNNs and training](#cnns-and-training) · [Evaluation](#how-well-does-it-work) · [The Ghost Population](#the-ghost-population) · [Field use and future scope](#field-use-and-future-scope)

## Mission 02 in the dashboard

**Try a short investigation.** Open Sounds, pick a recording and select a call on its spectrogram. Play the clip, check the predicted species against the expert annotations where available, then visit Discovery to see which patterns recur across recordings. For your own evidence, open Analyse and add the time, place and weather if known. Pair a photo with a recording only if they capture the same event.

| Requirement | How the platform handles it | Where to look |
| --- | --- | --- |
| **A · Data preparation** | Connects recordings, photos, call intervals, species codes and environmental tables. Checks for duplicate files, inconsistent annotations and missing evidence. | [Data audit](datasets/QUALITY.md) |
| **B · Acoustic and visual recognition** | Scores simultaneous calls independently, separates animal sounds from background noise and looks for multiple animals in a frame. Flags blur, darkness and poor contrast. | [Sounds](https://beyond-the-canopy-alpha.vercel.app/recordings) · [Camera traps](https://beyond-the-canopy-alpha.vercel.app/camera) |
| **C · Multimodal reasoning** | Combines sound and photo predictions only for a shared event. Keeps disagreements visible and works with either sensor alone. | [Sound + photo](https://beyond-the-canopy-alpha.vercel.app/fusion) |
| **D · Pattern discovery** | Learns similarities without species labels, groups recurring unfamiliar signals and checks for environmental artefacts. | [Discovery](https://beyond-the-canopy-alpha.vercel.app/discovery) |
| **E · Open-set recognition** | Checks the closest training examples before accepting a label. Can flag unfamiliar signals or leave a low-confidence case unresolved. | [Analyse](https://beyond-the-canopy-alpha.vercel.app/analyse) |
| **F · Ecology and explanations** | Compares activity by hour, regional sightings, habitat and rainfall. Shows confidence, similar examples and reasons for prioritising an observation. | [Ecology](https://beyond-the-canopy-alpha.vercel.app/ecology) · [Review queue](https://beyond-the-canopy-alpha.vercel.app/queue) |

## What earns a closer look?

The [published analysis](https://beyond-the-canopy-alpha.vercel.app/data/_overview.json) covers **258,628 two-second sound windows and 1,047 photos**. A single call can occupy several overlapping windows. These counts describe model decisions, so they cannot tell us how many animals were present.

| Decision | Meaning for a reviewer | Sound windows | Photos |
| --- | --- | ---: | ---: |
| Known species | A familiar label clears the model's acceptance checks. | 116,777 | 581 |
| Potentially unfamiliar | The signal looks biological but differs from familiar examples. | 28,402 | 36 |
| Noise or false detection | Silence, background noise or an empty frame could explain the observation. | 75,651 | 115 |
| Ambiguous | The evidence is weak or conflicting. | 37,798 | 315 |

**Recurrence matters.** Five overlapping windows can capture one long whistle. A similar whistle on five separate recordings is a stronger reason to investigate. The [audio queue](canopy/analysis/run.py) scores priority from 0 to 100 using novelty, signal quality, biological evidence, recurrence and ecological surprises. Reviewers can inspect the original evidence and closest training examples before confirming, rejecting or requesting further investigation in the local app.

**A cluster is a lead.** Two of seven sound groups and all 21 image groups passed the automated artefact checks. The largest surviving sound group spanned 219 recordings. Among its 387 labelled windows, only 196 shared the most common label, Red-whiskered Bulbul. This is why a human still needs to listen before assigning a species to the group.

<details>
<summary><strong>How novelty, conflicting evidence and clustering work</strong></summary>

- [Novelty detection](canopy/analysis/openset.py) compares a signal with up to ten nearest training examples of the predicted class. It scales their average cosine distance by `1.5 − top species score`. An ordinary species missing from training can look unfamiliar.
- [Evidence fusion](canopy/analysis/fusion.py) weights each model by its measured reliability and lets it abstain from labels it cannot recognise. A timestamp can narrow the audio to the moment of the photo. A gap below 0.15 between the leading combined scores leaves the decision ambiguous. Treat the combined score as a guide to review. It has no probability calibration.
- [Ecological checks](canopy/analysis/ecology.py) adjust hourly activity for how often the forest was recorded. [Habitat checks](canopy/analysis/habitat.py) compare nearby land cover with regional observations where enough records exist. An unexpected match can move up the queue. Gaps in local sightings alone cannot rule out a species.
- [Clustering](canopy/analysis/cluster.py) reduces learned features to at most 16 principal components. HDBSCAN finds dense groups and can leave isolated observations unassigned. Photos are grouped separately by collection. Warnings flag weak signals, noise-dominated groups, short bursts from one recording and poor-quality images.

</details>

## Datasets and sources

The Western Ghats recordings anchor the project. The counts below describe our selections from each source. Only a subset of those examples went into each training run.

| Original source | Data used | Purpose |
| --- | --- | --- |
| [Western Ghats soundscapes](https://zenodo.org/records/16881041) · Vijay Ramesh and colleagues | 1,115 labelled recordings across 45 site codes, 30,324 annotation rows and a 116-species reference list | Call timing, taxonomy, recognition, activity patterns and species held out for evaluation. The latest analysis retained 990 distinct recordings. |
| [Western Ghats unlabelled audio](https://zenodo.org/records/16881041) | 20 additional recordings | Explore patterns without expert call labels. |
| [ESC-50](https://github.com/karolpiczak/ESC-50) · Karol J. Piczak | 2,000 five-second clips across 50 categories | Mix real background sounds into training and test responses to unfamiliar sounds. |
| [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) | 606 US images | Bird, bobcat, coyote, raccoon and empty frames. Deer held out for novelty testing. |
| [Annamites Camera Traps](https://lila.science/datasets/swg-camera-traps) · Saola Working Group | 200 images from Laos and Vietnam | Common palm civet, Eurasian wild pig, sambar and empty frames. Silver pheasant held out. |
| [iNaturalist](https://www.inaturalist.org/pages/developers) | 241 research-grade Indian bird photos across six species | Field-photo recognition and comparison with bird calls. |
| [MammAlps](https://zenodo.org/records/15588220) | 126 synchronised audio/video pairs from the Swiss Alps | Compare sound, video and their combined predictions on the same events. |
| [Jorhat field video](https://commons.wikimedia.org/wiki/File%3ARed-whiskered_bulbul_%28Pycnonotus_jocosus%29_in_Jorhat%2C_Assam_DSC_7193.webm) · JyotiPN | One paired field observation | Inspect the conflicting predictions in the opening example. |
| [GBIF](https://techdocs.gbif.org/en/openapi/v1/occurrence) | 300 georeferenced regional bird records | Check local sightings and typical habitat. |
| [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) | 946 daily Western Ghats records and 366 Ooty reference days | Relate weather to recording conditions and noise. |
| [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) | One 10 m land-cover tile, `N09E075` | Compare tree cover, cropland, water and other habitat types. |

See [source notes and licences](datasets/SOURCES.md) and [individual photo credits](https://beyond-the-canopy-alpha.vercel.app/credits). Reuse terms vary by collection. ESC-50, MammAlps and some GBIF records carry non-commercial restrictions.

<details>
<summary><strong>Data quality, missing observations and evaluation splits</strong></summary>

- The [annotation audit](datasets/QUALITY.md) found 35 duplicate rows, 761 zero-length call marks and 22 unresolved species codes. The pipeline removes duplicates, expands point marks to half a second and excludes unresolved codes from species targets. Unlabelled intervals may still contain wildlife.
- The [audio duplicate check](canopy/data/duplicates.py) found 125 likely duplicate pairs, including 67 across split boundaries. The v3 run kept one copy per pair. Both expanded experiments preserved the [original 57 recording assignments](models/audio_cnn-recordings.csv).
- Audio splits group recordings by site and day. A site can appear on different days in training and testing. ESC-50 uses folds 1–3 for training, 4 for validation and 5 for testing. The updated loader removed two validation clips with sources also present in the test fold.
- Camera images are grouped by camera location and iNaturalist photos by observer. Crops stay with the parent frame. MammAlps retains its benchmark split of 83 training, 15 validation and 28 test pairs.
- The published audio totals cover 990 labelled recordings, 20 unlabelled recordings, 400 ESC-50 test clips and the Jorhat soundtrack. The public queue shows a selection.

</details>

## How we used Adaption Labs

We used [Adaption Labs](https://adaptionlabs.ai/) and its [Invent API](https://docs.adaptionlabs.ai/adaptive-data/invent-a-dataset) from Google Colab to generate **100 fictional wildlife review cases**. Each case paired a structured evidence record with a short sample reviewer note. This let us test what a researcher would see when a camera missed an event, two sensors disagreed or one call appeared in several overlapping windows.

We held back 28 cases for review and tested 72 in a separate offline dashboard. We started with 20 of those cases, five per decision category. **All 72 passed the display checks.** The dashboard preserved the supplied decisions, marked missing evidence as unavailable, kept unrelated events separate and counted repeated windows from one recording only once.

The note checks flagged **four generated notes** that assumed the animal in the photo made the call. That is the same risk illustrated by the Jorhat video. Because each case came with a decision, these tests measured interface behaviour only. We kept the synthetic cases out of CNN training, accuracy measurements and the live investigation queue.

## CNNs and training

We trained every convolutional neural network (CNN) **from random weights**, without pretrained models. Five networks run in the browser. Two larger audio experiments and two smaller networks for the paired benchmark have separate reports.

| Model and training report | Role | What it learns |
| --- | --- | --- |
| [audio_cnn](models/audio_cnn.json) | Live sound classifier | Five bird species, animal sound and background noise. Independent scores allow several calls at once. |
| [image_inaturalist](models/image_inaturalist.json) | Live bird classifier | Six Indian bird species in field photographs. |
| [image_caltech](models/image_caltech.json) | Live camera classifier | Four animal categories and an empty-frame class. |
| [image_swg](models/image_swg.json) | Live camera classifier | Three mammal species and an empty-frame class. |
| [detector](models/detector.json) | Live animal detector | Finds animal centres and bounding boxes so the relevant classifier can examine each crop. |
| [audio_cnn_v2](models/audio_cnn_v2.json) · [audio_cnn_v3](models/audio_cnn_v3.json) | Expanded experiments | 34 and 63 bird species respectively, plus animal sound and noise. |
| [mammalps_audio and mammalps_video](models/mammalps.json) | Paired benchmark | Fox, hare, wolf, red deer and roe deer from sound and three sampled video frames. |

The live sound and bird-photo models share three labels — **Gray-headed Canary-Flycatcher, Red-whiskered Bulbul and Palani Laughingthrush**. Sound also covers Indian Scimitar-Babbler and White-bellied Sholakili. Photos also cover Greenish Warbler, Malabar Whistling-Thrush and Black-and-orange Flycatcher.

<details>
<summary><strong>Network architecture, self-supervision and training runs</strong></summary>

1. **Prepare the input.** The [audio pipeline](canopy/common.py) converts 16 kHz mono sound into 64-band log-mel spectrograms. The model sees two seconds at a time, advancing one second per step. Photo classifiers take 128 × 128 RGB images.
2. **Learn similarity.** The [shared CNN architecture](canopy/nets.py) uses four blocks with 32, 64, 128 and 128 channels. Each has two 3 × 3 convolutions, batch normalisation, ReLU and max pooling. Global mean and max pooling feed a 128-value representation. SimCLR-style contrastive training brings two altered versions of the same example closer together without using its label.
3. **Learn species names.** The [trainers](canopy/train) use AdamW and class-weighted losses to address uneven label counts. Audio uses independent sigmoid outputs and binary cross-entropy. Photos use softmax and cross-entropy. We mix background noise into calls at −5 to +15 dB signal-to-noise ratios and train on cropped, blurred and partially obstructed images.
4. **Locate animals.** A [separate detector](canopy/train/detector.py) maps a 256 × 256 frame to a 64 × 64 grid of likely centres, sizes and offsets. It suppresses duplicate boxes before classifying each crop.

| Audio run | Recordings by train / validation / test | Self-supervised windows | Labelled windows | Training time |
| --- | --- | ---: | ---: | ---: |
| Original · 57 | 29 / 1 / 27 | 10,781 | 7,141 | 7m 50s |
| [v2 · 485](models/audio_cnn_v2-inputs.csv) | 293 / 54 / 138 | 79,229 | 19,424 | 2h 16m 39s |
| [v3 · 990](models/audio_cnn_v3-inputs.csv) | 621 / 133 / 236 | 156,586 | 29,229 | 1h 13m 56s |

The two stages can reuse windows. Audio classifiers ran for 15 self-supervised and 30 supervised epochs, photo classifiers for 30 and 60. Earlier [NumPy baselines](canopy/train/baseline.py) used handcrafted features and one hidden layer for development checks.

</details>

## How well does it work?

We kept **Black-and-orange Flycatcher, Gray Junglefowl and Large-billed Leaf Warbler** out of the audio vocabulary to test unfamiliar calls. The current trainer excludes windows with any annotated overlap with those species from both training stages. The [expanded comparison](models/audio_cnn_v3-compare.md) scores both models on the same 236 test recordings and compares the five species they share.

| Measure | Live audio CNN | v3 candidate |
| --- | ---: | ---: |
| Known-species macro-F1, giving each species equal weight | 0.389 | **0.457** |
| Background noise rejected | **92.0%** | 91.0% |
| Held-out species windows flagged as unfamiliar | **6.7%** | 0.1% |
| Known calls wrongly flagged as unfamiliar | 1.4% | **0.1%** |
| Ability to rank unfamiliar calls above known calls (AUROC) | **0.837** | 0.734 |

**Why keep the smaller model?** The larger model improved recognition of familiar birds but almost stopped flagging unfamiliar calls. Even the live model flagged only about seven in every hundred held-out windows and assigned a known label to roughly two thirds. A quiet review queue can still hide a rare call.

<details>
<summary><strong>Photo accuracy, animal detection, sensor comparisons and testing limits</strong></summary>

- **Earlier audio tests.** The [v2 comparison](models/audio_cnn_v2-compare.md) improved shared-label macro-F1 from 0.411 to 0.455 on 138 test recordings. A [separate calibration experiment](models/audio_cnn-openset.md) raised the original model's unfamiliar flag rate from 3.2% to 6.1% on that split, at the cost of more background noise passing through.
- **Photo recognition.** Known-label accuracy was 45.8% on iNaturalist, 30.1% on Caltech and 37.5% on the Annamites collection. The test sets contained 24, 128 and 43 photos respectively, including any held-out classes. The novelty tests also use images from other collections, so different backgrounds can influence the results.
- **Multiple animals.** Across 110 known-animal and empty test frames, the detector reached 0.270 average precision at 50% box overlap and 23.7% recall. Only three frames contained several animals. The model counted one of those correctly.
- **Paired sensors.** On 28 MammAlps test clips, sound alone reached 60.7% accuracy, video alone 39.3% and both together 53.6%. All 15 validation clips used for weighting showed deer. Separate sensor results remain essential.
- **Generalisation.** All 57 original forest recordings came from one site, with just one recording for validation. The [evaluation audit](docs/AUDIT.md) documents the later calibration and split checks. Rare species remain hard to recognise. We still need independent tests at entirely new sites and across seasons.

</details>

## The Ghost Population

**Did wildlife disappear, or did the sensors stop detecting it?** The [bonus mission dashboard](https://beyond-the-canopy-alpha.vercel.app/trends) explores this question on a separate synthetic dataset supplied by the organisers. Six tables describe sites, species, surveys, detector outputs, habitat and reference occupancy. They cover 120 sites, 10 species, three regions and four survey waves, with 5,864 survey rows and 58,637 detector outputs before cleaning.

For one mammal in the north (SP02), the share of sites reporting a detection fell by 20 percentage points. Recorder uptime in the region also fell from 70% to 33%. After accounting for survey conditions, the model estimated a decline of just 3.4 points. Its 90% uncertainty interval ranged from a 15-point decline to a 10-point increase. That range includes no change at all.

- **Estimate presence.** The [offline pipeline](canopy/ghost) cleans duplicate rows and inconsistent values. It treats surveys with zero active minutes as missing evidence. Gradient-boosted models account for effort, firmware, noise, rain and obstruction, then score all 16 possible four-wave presence histories. These give a probability of presence for each wave and of local loss between the first and last waves.
- **Measure uncertainty.** Five-fold testing on 60 labelled calibration sites gave 90.3% presence accuracy, compared with 74.2% for raw detections. The model correctly called five of 11 regional declines and missed six. The other 60 sites remain blind, with no reference labels used.
- **Plan field visits.** Estimated losses, conservation importance and uncertainty put the north first for investigation. The [verification planner](canopy/ghost/run.py) selected 20 blind sites within the 30-unit budget, with eight in the north, four in the centre and eight in the south. Every region receives at least two visits.

## Field use and future scope

The [React and TypeScript dashboard](app/web/src) runs the five exported models through [ONNX Runtime Web](app/web/src/lib/inference). Files and coordinates stay on the visitor's device during a browser check. With the models and data on site, the [FastAPI application](app/api.py) supports offline analysis and saves review decisions locally. [PyTorch training](canopy/train) and [batch analysis](canopy/analysis) run separately.

**A practical first pilot** would use existing recordings and camera traps in one survey area. Have experts compare a ranked queue with a random sample from the same survey. Measure useful leads per review hour, false alarms and the unfamiliar calls missed among low-priority clips.

The next priorities are to collect more regional examples of rare species and overlapping calls, improve unfamiliar-call detection and animal localisation, and validate updates on unseen sites. Over several seasons, verified observations could help teams track recurring signals and plan follow-up surveys. **An unfamiliar flag starts an investigation.** Confirming a species or a population decline still takes independent evidence.
