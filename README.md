# Beyond the Canopy

**Find the forest recordings and camera-trap photos that deserve a second look.**

[Explore the dashboard](https://beyond-the-canopy-alpha.vercel.app/) · [Try your own file](https://beyond-the-canopy-alpha.vercel.app/analyse) · [See the results](https://beyond-the-canopy-alpha.vercel.app/models) · [View source and photo credits](https://beyond-the-canopy-alpha.vercel.app/credits)

Imagine you have one morning to review a week of forest recordings. A bird calls through the rain. A camera fires a few seconds later. The photograph is clear, the call is faint, and there could easily be a second bird outside the frame. **Which part would you listen to again? What would you need to see before putting a species name in your field notes?**

We built Beyond the Canopy for that moment. It marks promising stretches of sound, draws boxes around animals, groups similar observations and explains why each one is worth checking. It can leave a question open. The person reviewing the evidence gets the last word.

A field researcher can use it to find recurring calls across recording days. A camera-trap reviewer can inspect an individual animal in a crowded frame. A survey coordinator can check whether an apparent decline coincides with recorder downtime before spending a limited field budget on a return visit.

This project grew out of **Ooty Hacks 2026, Mission 02**. The main acoustic study uses the Western Ghats of India. The cameras, field photographs and paired videos come from several different regions. We keep those collections separate so a camera trap in one country never becomes evidence for a bird call in another.

## Find your way around

| If you want to… | Start here |
| --- | --- |
| Try it without installing anything | [A five-minute tour](#a-five-minute-tour) |
| See what happens when the models disagree | [One bird, two answers](#one-bird-two-answers) |
| Check where the data came from | [Dataset atlas](#dataset-atlas) · [Data quality and splits](#data-quality-and-splits) |
| Understand every network | [Model inventory](#model-inventory) · [Inside the CNNs](#inside-the-cnns) · [Species index](#species-index) |
| Interpret the decisions and rankings | [How decisions work](#how-decisions-work) · [Discovery and review](#discovery-and-review) |
| Look at the scores and their limits | [Evaluation](#evaluation) · [The Ghost Population](#the-ghost-population) |
| Run, train or extend the project | [Local setup](#local-setup) · [Training](#training) · [Browser deployment](#browser-deployment) · [Developer reference](#developer-reference) |

## A five-minute tour

**Start with something familiar.** Open [Analyse](https://beyond-the-canopy-alpha.vercel.app/analyse), choose **Quick check** and select a short recording. A good first test is the [five-second ESC-50 rain recording](https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-21189-A-10.wav). Save the WAV, then select it in the page. Our browser check marked all three windows as background noise. That is useful behaviour for someone working through hours of wet-season recordings.

**Try a photo next.** Pick the collection that matches the camera and region. Use iNaturalist for the six supported bird species, SWG for the Annamites camera traps, or Caltech for the US camera traps. A sharp photo of a species outside that list can still get a confident wrong answer. Check the model's vocabulary before trusting its best guess.

**Try two files together.** Open **Combined report**. Add a photo and a recording. If they belong to one event, tick the same-moment box and enter when the photo was taken, in seconds from the start of the sound. Otherwise, leave the box clear. The page reports the evidence separately. Time, location and weather are optional.

| Page | What to look for |
| --- | --- |
| [Field station](https://beyond-the-canopy-alpha.vercel.app/) | The size of the analysed collection and the distribution of decisions |
| [Sounds](https://beyond-the-canopy-alpha.vercel.app/recordings) | Play a clip and follow the spectrogram. Time runs left to right, frequency increases upwards and brighter patches carry more energy. |
| [Camera traps](https://beyond-the-canopy-alpha.vercel.app/camera) | Compare the whole-frame prediction with individual animal crops and available expert boxes. |
| [Discovery](https://beyond-the-canopy-alpha.vercel.app/discovery) | Look for a pattern that returns in another recording or camera. Inspect the examples before assigning meaning to a group. |
| [Review queue](https://beyond-the-canopy-alpha.vercel.app/queue) | Read the reasons behind each priority score. The local app lets you save a decision, correction and note. |
| [Sound + photo](https://beyond-the-canopy-alpha.vercel.app/fusion) | Compare the same event with both sensors and with each sensor alone. |
| [Ecology](https://beyond-the-canopy-alpha.vercel.app/ecology) | Examine time of day, rain, habitat and the coverage of regional observations. |
| [Real trends](https://beyond-the-canopy-alpha.vercel.app/trends) | Explore a separate, synthetic survey challenge about detection failures and population change. |
| [Results](https://beyond-the-canopy-alpha.vercel.app/models) | Inspect training curves, model versions and held-out performance. |
| [Credits](https://beyond-the-canopy-alpha.vercel.app/credits) | Trace each collection and individual bird photograph to its source. |

The public site runs new checks in the browser. It downloads the required models on first use. Files and coordinates stay on your device. The saved pages show a published snapshot, while the local app can browse the complete local collection and keep a review history.

### How an observation reaches a reviewer

```mermaid
flowchart TD
    A[Forest recording] --> B[Two-second spectrograms]
    C[Field photo or camera frame] --> D[Whole frame and optional animal crops]
    B --> E[Audio CNN]
    D --> F[Collection-specific photo CNN]
    E --> G[Compare each prediction with its own training examples]
    F --> G
    G --> H[Decision and reason for each observation]
    H --> I[Personal check]
    I --> J[Separate results or a confirmed same-event report]
    H --> K[Batch analysis of the field collection]
    K --> L[Group recurring patterns and rank observations]
    L --> M[Human review and field notes]
```

The fork matters. A personal file checked on the public site never joins the research collection or changes its review queue.

## One bird, two answers

The [Jorhat field video](https://commons.wikimedia.org/wiki/File:Red-whiskered_bulbul_(Pycnonotus_jocosus)_in_Jorhat,_Assam_DSC_7193.webm) from Assam is a good way to understand why the app shows disagreement. The source identifies the visible bird as a **Red-whiskered Bulbul**. It says nothing about who made each sound.

| Evidence from this video | What the project recorded |
| --- | --- |
| Sound from seconds 3–6 | The highest species score was Red-whiskered Bulbul, about 99%. |
| Frame at second 4 | The highest photo score was Greenish Warbler, about 53%. This fell below the photo model's acceptance threshold. |
| Both together | The top combined score was about 58% for Red-whiskered Bulbul. The models disagreed and the final decision stayed **ambiguous**. |

A reviewer can check the visible bird against the source, play the call again, and leave the caller unresolved. These scores describe what the models did on one clip. They tell us very little about how well either model will handle the next recording.

## Dataset atlas

The table counts files present for the project runs. The sources are much larger in several cases. Downloaded files, examples used to fit a model, and items displayed on the website are three different counts.

### Field recordings, photographs and video

| Collection and original source | Local selection | What it contributed |
| --- | --- | --- |
| [Western Ghats soundscapes](https://zenodo.org/records/16881041) · Vijay Ramesh and colleagues | 1,115 labelled FLAC recordings from 45 site codes, 30,324 annotation rows and 116 named species in the lookup table | Expert call intervals, species labels, time-of-day activity and audio evaluation. After checking repeat audio, 990 recordings remained for v3. |
| [Western Ghats unlabelled collection](https://zenodo.org/records/16881041) | 20 FLACs from an archive of 4,800 | Extra material for discovery. Optional self-supervised training requires an explicit flag. These recordings may contain held-out species. |
| [ESC-50](https://github.com/karolpiczak/ESC-50) · Karol J. Piczak | 2,000 five-second WAV files, 50 categories, five official folds | Background examples and noise mixing. Animal categories give an additional test of unfamiliar sounds. The dashboard includes 400 fold-five files. |
| [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) · Beery, Van Horn and Perona | 600 selected US images plus six supplementary images in the original run, 606 total | 101 each of bird, bobcat, coyote, deer, raccoon and empty. Deer was held out of species training. Image labels and box annotations serve different tasks. |
| [Northern and Central Annamites Camera Traps 2.0](https://lila.science/datasets/swg-camera-traps) · Saola Working Group | 200 images from Laos and Vietnam, 40 per label | Common palm civet, Eurasian wild pig, sambar, silver pheasant and empty. Silver pheasant was held out. Box annotations also supplied training crops. |
| [iNaturalist observations](https://www.inaturalist.org/pages/developers) · [API](https://api.inaturalist.org/v1/docs/) | 241 research-grade Indian bird photographs across six species | Field-photo recognition. One eligible photograph per observation, grouped by observer. Ordering results by votes favours popular photographs. |
| [MammAlps](https://zenodo.org/records/15588220) · Gabeff and colleagues | 126 synchronised audio/video pairs selected from benchmark 1 in the Swiss Alps | Tests what happens with sound alone, video alone and both together. Small, short clips are overrepresented. Each pair counts as one example. |
| [Jorhat, Assam video](https://commons.wikimedia.org/wiki/File:Red-whiskered_bulbul_(Pycnonotus_jocosus)_in_Jorhat,_Assam_DSC_7193.webm) · JyotiPN | One WebM field observation | The paired example above. Its source label describes the visible animal. |

The original starter pack also contained a Western Ghats dawn chorus, the rain WAV and the six supplementary camera images. The two audio files overlap the main collections. Counting them again would inflate the dataset. The hosted camera results cover **1,047 photographs** across the three image collections.

The [Western Ghats release](https://zenodo.org/records/16881041) spans July 2018 to January 2021 and contains more than 79 hours of expert-annotated sound. The project uses `annotation.csv` for call times, `species.csv` to translate short bird codes and `recording_location.txt` for the approximate study area. The recordings cover several forest sites. A detection in this collection is not evidence that the species was recorded in Ooty itself.

For ESC-50, the [downloader](canopy/data/download.py) prioritises 12 useful backgrounds, including rain, wind, thunder, chainsaws, engines and aircraft. The [trainer](canopy/train/audio.py) uses a separate rule once all files have arrived. It sets aside 12 animal categories such as frogs, insects, birds and dogs, and treats the other categories as background. This is why the number downloaded first and the number available for training differ.

### Place, time and weather

| Source | What was downloaded | How it affects a report |
| --- | --- | --- |
| [GBIF occurrence search](https://techdocs.gbif.org/en/openapi/v1/occurrence) | One sample of 300 georeferenced Indian bird records within 11.0–11.8° N and 76.3–77.2° E | Adds regional sighting counts and a basis for habitat profiles. A species missing from 300 records can still live there. |
| [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) | 946 daily rows for the Western Ghats from 1 July 2018 through 31 January 2021, plus 366 rows for Ooty in 2020 | Daily rainfall and temperature context. The batch analysis reads the Western Ghats series. The Ooty series is a separate reference. For a personal check, the visitor supplies weather if known. |
| [ESA WorldCover 2021 v200](https://esa-worldcover.org/en/data-access) | One 10 m land-cover tile, `N09E075`, covering roughly 9–12° N and 75–78° E | Estimates nearby tree cover, cropland, water and other land types. The browser uses a smaller copy sampled about every 93 m. |
| Western Ghats annotation times | Local recording hour and the number of recordings available at each hour | The activity profile uses training annotations and adjusts for recording effort. Lots of dawn recordings can otherwise make every species look like a dawn specialist. |

For a user-supplied point, the app looks about 500 m around it. It compares that mix with land cover around regional occurrences, each sampled within 100 m. A habitat comparison needs at least three usable regional records. Outside the available map, the app skips that part. The original Western Ghats collection provides an approximate shared location, so the batch analysis uses a much broader 5 km neighbourhood. A land-cover map from 2021 cannot describe every past habitat change.

### Other inputs and their boundaries

- **The Ghost Population** came from the hackathon organisers. Its six CSV files describe synthetic surveys, detector outputs and reference occupancy. They are used only for the [population-trend challenge](#the-ghost-population).
- **Fictional interface checks** used a separate set of 100 sample records. Seventy-two went through the display checks and 28 were held back. Their purpose was to test missing evidence, contradictory notes and presentation. They contributed no training labels, accuracy figures or entries in the live review queue.
- **BirdCLEF and Xeno-canto** were considered during sourcing. This repository uses no separate download from either service. The [collection guide](datasets/SOURCES.md) documents access constraints and possible overlap.

### Credits and reuse

The links above point to the original sources. The project keeps per-photo credit and licence information in the image manifests. The [public credits page](https://beyond-the-canopy-alpha.vercel.app/credits) lists the individual iNaturalist photographers.

- Western Ghats audio and annotations use CC BY 4.0. The general [ESC-50 licence](https://github.com/karolpiczak/ESC-50/blob/master/LICENSE) is CC BY-NC 3.0. The ESC-10 subset uses CC BY 3.0.
- Both camera-trap collections use [CDLA Permissive 1.0](datasets/CDLA-Permissive-1.0.txt). Their local manifests contain selected and reformatted metadata.
- The iNaturalist selection contains 233 CC BY photos and eight CC0 photos. The project records each observation URL and attribution.
- MammAlps uses CC BY-NC 4.0. The Assam video uses CC BY-SA 4.0. Retain the creator credit and applicable terms when reusing material.
- The GBIF sample contains 213 CC BY-NC, 86 CC BY and one CC0 record. Open-Meteo and ESA WorldCover are credited under CC BY 4.0. The smaller browser map was sampled from the ESA WorldCover 2021 product.

Treat the collection terms individually, especially for commercial reuse. The raw archives, organiser data and private review records are outside this repository.

## Data quality and splits

### Where the extra 125 recordings went

Some recordings in the Western Ghats archive appear under two site numbers. Different filenames can therefore put essentially the same sound on both sides of an evaluation. [The duplicate check](canopy/data/duplicates.py) first narrows the search to files with the same date and start time. It then compares the first minute of their log-mel spectrograms. A correlation above 0.99 marks a likely duplicate.

The local check found **125 pairs**, including **67 pairs across split boundaries**. We kept one copy for the v3 experiment and the main analysis. The v3 manifest preserves all 1,115 filenames and records which 990 were accepted. This check can miss copies with altered timestamps or substantial edits.

| Check | What the code does |
| --- | --- |
| Annotation quality | Collapses repeated species labels within a window. The [quality audit](datasets/QUALITY.md) found 35 exact duplicate rows, 761 zero-length point marks and 22 unresolved species codes. Point marks are widened to half a second. Unresolved codes are excluded from species targets. |
| Call overlap | A species normally needs at least 0.1 seconds of overlap with a window. In the current trainer, **any** overlap with a held-out species excludes the window from both training stages. |
| Missing labels | Unmarked forest intervals may contain faint calls. The supervised stage uses annotated biological windows and separate background examples. |
| Recording separation | The recorded audio experiments use a site-and-day key with salt 1. All windows of a recording stay together. The same site can recur on another day. |
| ESC-50 separation | Folds 1–3 train, fold 4 validates and fold 5 tests. Two source recordings crossed the validation/test boundary. The updated loader keeps the test-side copies, leaving 1,200 / 398 / 400 clips before silent-window filtering. |
| Photographs | Split by camera location for both trap collections and by observer for iNaturalist. Crops inherit their parent image's split. |
| Audio/video | MammAlps retains its official benchmark train, validation and test membership. |
| Incomplete downloads | Partial files are excluded. The acquisition code checks sizes, archive members and checksums where available. |

The original 57-recording run predates some of these safeguards. We retained the historical scores and documented the changes in the [evaluation audit](docs/AUDIT.md). The [compact assignment file](models/audio_cnn-recordings.csv) lets a new checkout recover those 57 assignments. Both expanded runs report zero original recordings moved and zero missing.

There is a subtle reason for pinning those assignments. With at least six site-days, the audio trainer groups recordings by site and day. With fewer, it falls back to grouping by file. It searches for a hash salt that populates all three splits. Adding recordings can change which salt it chooses. In this project an unpinned refresh would have moved 29 of the original 57 files between splits, making the before-and-after comparison misleading.

## Model inventory

A **convolutional neural network** (CNN) looks for local patterns. On a photograph those patterns might be edges, fur or a silhouette. On a spectrogram they might be a rising whistle, a repeated note or a broad wash of rain. Each task has a separate network with its own learned weights.

The browser has **five deployed networks**. The training project also produced two experimental audio networks and two smaller networks for the paired-video benchmark. Parameter counts below include the training-time projection layers stored in the checkpoints. Exported inference graphs can be smaller.

| Model and report | What goes in and comes out | Parameters | Recorded training time |
| --- | --- | ---: | ---: |
| [audio_cnn](models/audio_cnn.json) · live | One spectrogram → five independent bird scores, noise and animal sound | 641,127 | 7 min 50 s |
| [image_inaturalist](models/image_inaturalist.json) · live | Field photo → six bird labels | 641,574 | 1 min 12 s |
| [image_swg](models/image_swg.json) · live | Annamites frame or crop → three mammals and empty | 641,316 | 1 min 24 s |
| [image_caltech](models/image_caltech.json) · live | US camera frame or crop → four animal categories and empty | 641,445 | 1 min 26 s |
| [detector](models/detector.json) · live | Camera frame → likely animal centres, sizes and offsets | 989,093 | 4 min 5 s |
| [audio_cnn_v2](models/audio_cnn_v2.json) · experiment | 34 species plus noise and animal sound | 644,868 | 2 h 16 min 39 s |
| [audio_cnn_v3](models/audio_cnn_v3.json) · experiment | 63 species plus noise and animal sound | 648,609 | 1 h 13 min 56 s |
| [mammalps_audio](models/mammalps.json) · benchmark | First audio window → five mammal labels | 188,181 | 1 min 14 s for both networks together |
| [mammalps_video](models/mammalps.json) · benchmark | Three sampled frames → five mammal labels | 188,469 | Included in the paired run above |

These are elapsed times from the saved experiments on the project machine with an RTX 4050. Decoding, cached features, available memory and other work on the machine affect the measurements. Use the times as a record of these runs.

<details>
<summary><strong>Earlier NumPy baselines and what they measured</strong></summary>

Before the CNNs, [the baseline trainer](canopy/train/baseline.py) used hand-built spectral or image features, a 48-unit hidden layer and a masked-feature reconstruction task. Each classifier then learned from labelled examples. These runs helped check the input pipeline.

| Report | Training / validation examples | Validation result |
| --- | ---: | --- |
| [Audio](models/audio.json) | 1,029 / 258 | Micro-F1 0.698 on four bird labels and an environment label |
| [Animal presence](models/presence.json) | 15 / 4 | 3 of 4 validation frames correct |
| [Caltech categories](models/caltech.json) | 12 / 3 | 2 of 3 correct |
| [iNaturalist birds](models/inaturalist.json) | 21 / 7 | 2 of 7 correct |

The early audio run drew from just six forest recordings and 179 environmental clips. A large number of overlapping windows can make a small collection look misleadingly large. These early validation results have no independent test set.

</details>

## Inside the CNNs

### How a sound becomes a picture

1. FFmpeg decodes the local recording to one channel at 16,000 samples per second. A two-second sound contains 32,000 samples.
2. A 512-sample Hann window looks at roughly 32 ms at a time. Moving it forward by 160 samples produces a new spectrum every 10 ms.
3. The code groups power into 64 mel frequency bands between 150 Hz and 8 kHz, then takes the natural logarithm after adding a small floor of `1e-8`. This lets faint and loud parts coexist on the same plot.
4. The CNN sees 200 frames at once and advances by 100. The input shape is **1 × 64 × 200** in channels, frequency and time. Short clips receive a padded window. Longer files produce complete windows only.
5. A five-second recording produces 497 complete spectral frames, so there are three full model windows starting at seconds 0, 1 and 2. A call near second 1.5 can appear in both of the first two predictions.

The local pipeline caches the log-mel features and reads windows as needed. [Signal processing](canopy/common.py) and [the audio trainer](canopy/train/audio.py) show the exact feature and sampling rules.

### Shared classifier architecture

The live photo networks receive **3 × 128 × 128** RGB tensors. Both image and sound inputs are standardised separately for each example. The [shared network](canopy/nets.py) has four convolutional blocks. Each block repeats a 3 × 3 convolution, batch normalisation and ReLU twice, followed by 2 × 2 max pooling.

| Stage | Sound shape | Photo shape |
| --- | --- | --- |
| Input | 1 × 64 × 200 | 3 × 128 × 128 |
| Block 1 | 32 × 32 × 100 | 32 × 64 × 64 |
| Block 2 | 64 × 16 × 50 | 64 × 32 × 32 |
| Block 3 | 128 × 8 × 25 | 128 × 16 × 16 |
| Block 4 | 128 × 4 × 12 | 128 × 8 × 8 |
| Global mean and maximum, concatenated | 256 values | 256 values |
| Dropout 0.2, linear layer, batch normalisation and ReLU | 128 values | 128 values |
| Prediction head | Independent sigmoid scores | Softmax over the collection's labels |

The **128 values** are an embedding, a compact description of the example. The global mean captures patterns spread across the input. The maximum keeps a strong response even when it occupies only a small area. A separate 128 → 128 → 64 projection supports contrastive training.

### How we trained the classifiers

**First, learn similarity.** The trainer makes two altered versions of each training example. A SimCLR-style contrastive loss called NT-Xent encourages the pair to stay close while distinguishing other examples in the batch. The temperature is 0.2. This stage uses training examples without needing their class labels for the loss.

**Then, learn names.** Audio uses weighted binary cross-entropy so multiple birds can score highly together. The image task uses weighted cross-entropy and 0.1 label smoothing. The shared optimiser is AdamW with a OneCycle learning-rate schedule, peak rate 0.002 and weight decay 0.001. The recorded seed is 2026.

| Recipe | Audio classifiers | Photo classifiers |
| --- | --- | --- |
| Self-supervised / supervised epochs | 15 / 30 | 30 / 60 |
| Default batch size | 128 | 64 |
| Eligibility | At least 30 positive training windows per species | At least three eligible training photos per class |
| Augmentation | Gain changes, time and frequency shifts, masks and background mixing from −5 to +15 dB signal-to-noise ratio | Random resized crop, flip, colour changes, greyscale, blur and occlusion |
| Additional supervision | A typical supervised batch draws three biological windows for each background window. Added noise also sets the noise target. | Up to three annotated crops per eligible training frame, padded around the animal |

### The detector answers a different question

The [animal detector](canopy/train/detector.py) asks **where** an animal might be. A separate collection classifier asks **what** it might be. This is why the page can show one label for the full frame and a different label for a cropped animal.

A 256 × 256 RGB frame passes through four downsampling blocks and two upsampling stages with skip connections. At stride four, a 64 × 64 grid predicts a centre heatmap, width, height and two sub-cell offsets. Training uses focal loss for centres and L1 loss for size and offset. The run used 150 epochs and batches of 32.

At inference the detector looks for local peaks, keeps up to 20 candidates and applies the validation threshold of 0.25. It suppresses overlapping boxes at intersection-over-union of 0.5. The classifier sees a crop padded by 10% of its longer side. An empty result can mean the detector missed an animal. Check the original frame.

### The two MammAlps networks

[The paired benchmark](canopy/train/mammalps.py) uses a smaller width of 16, giving block widths of 16, 32, 64 and 64. Both networks train with labels for 60 epochs. The audio model gets the first two-second window. The visual model gets 96 × 96 frames at 20%, 50% and 80% of clip duration, then averages the frame probabilities. The five labels are fox, hare, red deer, roe deer and wolf. The species label describes the subject of the clip, so the recording may also contain unrelated sounds.

## Species index

These are the five labels the **live sound model** can name. The thresholds differ because the validation scores behave differently for each species.

| Bird | Dataset code | Score needed | Positive windows in the original test | Original F1 |
| --- | --- | ---: | ---: | ---: |
| Gray-headed Canary-Flycatcher | `gyhcaf1` | 0.25 | 2,241 | 0.838 |
| Red-whiskered Bulbul | `rewbul` | 0.80 | 1,517 | 0.795 |
| Palani Laughingthrush | `kerlau2` | 0.50 | 161 | 0.518 |
| Indian Scimitar-Babbler | `insbab1` | 0.50 | 8 | 0.013 |
| White-bellied Sholakili | `whbsho3` | 0.50 | 0 | No test positives |

The **bird photo model** knows Gray-headed Canary-Flycatcher (45 photos), Red-whiskered Bulbul (44), Palani Laughingthrush (45), Greenish Warbler (44), Malabar Whistling-Thrush (45) and Black-and-orange Flycatcher (18). Only the first three are shared with the live sound model.

The **audio holdouts** are Black-and-orange Flycatcher (`barfly1`), Gray Junglefowl (`grejun2`) and Large-billed Leaf Warbler (`lblwar1`). They let us ask whether the sound system notices a species it was never taught to name. A species held out of sound training can still be known to a different photo model.

For example, a field photo can suggest Black-and-orange Flycatcher even though the live microphone model has no score for that species. If you see that combination in a report, the photo is the only source contributing a species score for that bird.

<details>
<summary><strong>Full audio vocabulary across all three runs, including scientific names and training counts</strong></summary>

The union contains 64 species. One v2 label, Bar-winged Flycatcher-shrike, did not remain in v3. Counts are positive training windows, taken from the [original](models/audio_cnn.json), [v2](models/audio_cnn_v2.json) and [v3](models/audio_cnn_v3.json) reports. A dash means that run had no prediction head for that species. Multiple species can share one window. Names follow the Western Ghats release.

| Common name | Scientific name | Code | Original | v2 | v3 |
| --- | --- | --- | ---: | ---: | ---: |
| Ashy Drongo | *Dicrurus leucophaeus* | `ashdro1` | — | — | 84 |
| Asian Brown Flycatcher | *Muscicapa dauurica* | `asbfly` | — | — | 424 |
| Asian Emerald Dove | *Chalcophaps indica* | `emedov2` | — | — | 281 |
| Asian Fairy-bluebird | *Irena puella* | `asfblu1` | — | 264 | 1,049 |
| Bar-winged Flycatcher-shrike | *Hemipus picatus* | `bwfshr1` | — | 38 | — |
| Black-naped Monarch | *Hypothymis azurea* | `blnmon1` | — | — | 126 |
| Blyth's Reed Warbler | *Acrocephalus dumetorum* | `blrwar1` | — | 395 | 559 |
| Bronzed Drongo | *Dicrurus aeneus* | `brodro1` | — | 47 | 43 |
| Brown Fish-Owl | *Ketupa zeylonensis* | `brfowl1` | — | — | 44 |
| Brown-breasted Flycatcher | *Muscicapa muttui* | `brbfly2` | — | — | 311 |
| Brown-cheeked Fulvetta | *Alcippe poioicephala* | `brcful1` | — | 49 | 255 |
| Chestnut-headed Bee-eater | *Merops leschenaulti* | `chbeat1` | — | — | 71 |
| Common Tailorbird | *Orthotomus sutorius* | `comtai1` | — | 67 | 217 |
| Crested Serpent-Eagle | *Spilornis cheela* | `crseag1` | — | 70 | 206 |
| Crimson-backed Sunbird | *Leptocoma minima* | `crbsun2` | — | 229 | 904 |
| Dark-fronted Babbler | *Dumetia atriceps* | `dafbab1` | — | 45 | 84 |
| Eurasian Hoopoe | *Upupa epops* | `hoopoe` | — | — | 43 |
| Gray-breasted Prinia | *Prinia hodgsonii* | `gybpri1` | — | — | 96 |
| Gray-headed Canary-Flycatcher | *Culicicapa ceylonensis* | `gyhcaf1` | 3,134 | 6,383 | 6,378 |
| Great Hornbill | *Buceros bicornis* | `grehor1` | — | 47 | 203 |
| Greater Coucal | *Centropus sinensis* | `grecou1` | — | — | 124 |
| Greater Flameback | *Chrysocolaptes guttacristatus* | `grefla1` | — | — | 90 |
| Greater Racket-tailed Drongo | *Dicrurus paradiseus* | `grtdro1` | — | 157 | 686 |
| Green Warbler | *Phylloscopus nitidus* | `grnwar1` | — | 107 | 435 |
| Greenish Warbler | *Phylloscopus trochiloides* | `grewar3` | — | 489 | 382 |
| Indian Blue Robin | *Larvivora brunnea* | `inbrob1` | — | — | 118 |
| Indian Paradise-Flycatcher | *Terpsiphone paradisi* | `aspfly1` | — | — | 38 |
| Indian Peafowl | *Pavo cristatus* | `compea` | — | — | 89 |
| Indian Scimitar-Babbler | *Pomatorhinus horsfieldii* | `insbab1` | 114 | 650 | 1,126 |
| Indian Scops-Owl | *Otus bakkamoena* | `insowl1` | — | — | 94 |
| Indian White-eye | *Zosterops palpebrosus* | `indwhe1` | — | 72 | 332 |
| Jungle Babbler | *Argya striata* | `junbab2` | — | — | 132 |
| Jungle Myna | *Acridotheres fuscus* | `junmyn1` | — | — | 62 |
| Malabar Barbet | *Psilopogon malabaricus* | `crfbar1` | — | 119 | 371 |
| Malabar Gray Hornbill | *Ocyceros griseus* | `maghor2` | — | 164 | 322 |
| Malabar Parakeet | *Psittacula columboides* | `malpar1` | — | — | 47 |
| Malabar Trogon | *Harpactes fasciatus* | `maltro1` | — | — | 42 |
| Malabar Whistling-Thrush | *Myophonus horsfieldii* | `mawthr1` | — | 1,921 | 1,591 |
| Mountain Imperial-Pigeon | *Ducula badia* | `moipig1` | — | 142 | 285 |
| Nilgiri Flowerpecker | *Dicaeum concolor* | `plaflo1` | — | 90 | 461 |
| Orange Minivet | *Pericrocotus flammeus* | `scamin3` | — | — | 242 |
| Orange-headed Thrush | *Geokichla citrina* | `orhthr1` | — | 71 | 336 |
| Palani Laughingthrush | *Montecincla fairbanki* | `kerlau2` | 292 | 604 | 607 |
| Pale-billed Flowerpecker | *Dicaeum erythrorhynchos* | `pabflo1` | — | — | 45 |
| Plum-headed Parakeet | *Psittacula cyanocephala* | `plhpar1` | — | — | 71 |
| Puff-throated Babbler | *Pellorneum ruficeps* | `putbab1` | — | 78 | 614 |
| Red-vented Bulbul | *Pycnonotus cafer* | `revbul` | — | — | 131 |
| Red-whiskered Bulbul | *Pycnonotus jocosus* | `rewbul` | 1,600 | 4,065 | 4,052 |
| Rusty-tailed Flycatcher | *Ficedula ruficauda* | `rutfly6` | — | — | 65 |
| Small Minivet | *Pericrocotus cinnamomeus* | `smamin1` | — | — | 59 |
| Southern Hill Myna | *Gracula indica* | `sohmyn1` | — | 93 | 618 |
| Speckled Piculet | *Picumnus innominatus* | `spepic1` | — | 42 | 76 |
| Spotted Dove | *Streptopelia chinensis* | `spodov` | — | — | 68 |
| Square-tailed Bulbul | *Hypsipetes ganeesa* | `sqtbul1` | — | 191 | 305 |
| Velvet-fronted Nuthatch | *Sitta frontalis* | `vefnut1` | — | 54 | 83 |
| Vernal Hanging-Parrot | *Loriculus vernalis* | `vehpar1` | — | 58 | 213 |
| Wayanad Laughingthrush | *Pterorhinus delesserti* | `wynlau1` | — | — | 63 |
| White-bellied Blue Flycatcher | *Cyornis pallidipes* | `wbbfly1` | — | — | 213 |
| White-bellied Sholakili | *Sholicola albiventris* | `whbsho3` | 47 | 135 | 187 |
| White-bellied Treepie | *Dendrocitta leucogastra* | `whbtre1` | — | 114 | 154 |
| White-bellied Woodpecker | *Dryocopus javensis* | `whbwoo2` | — | — | 86 |
| White-breasted Waterhen | *Amaurornis phoenicurus* | `whbwat1` | — | — | 120 |
| White-cheeked Barbet | *Psilopogon viridis* | `whcbar1` | — | 605 | 808 |
| Yellow-browed Bulbul | *Iole indica* | `yebbul3` | — | 129 | 478 |

</details>

## How decisions work

A classifier always has a highest score. In a forest, the best label on a short list can still be a poor fit. We therefore ask a second question. **How much does this observation resemble the examples that taught the model that label?**

The model normalises the 128-value embedding and compares it with training embeddings for the predicted class. It finds up to ten neighbours by cosine similarity. The [novelty calculation](canopy/analysis/openset.py) combines their average similarity with the strength of the prediction.

```text
distance = 1 − mean(similarity of the closest training examples for the top class)
novelty  = distance × (1.5 − highest species score)
```

For example, if the nearest examples have mean similarity 0.80 and the top score is 0.70, the distance is 0.20 and the novelty is 0.16. This illustrative calculation explains the scale. The remaining checks still matter.

| Decision | What it means for a reviewer |
| --- | --- |
| **Known** | The prediction cleared the relevant class threshold and resembles training examples. Listen or look for corroborating detail. |
| **Potentially unfamiliar** | There is biological evidence, but the example is far from the known references. Check for distortion, an unusual call type or an ordinary species absent from training. |
| **Noise / false detection** | The recording is silent or dominated by background, or a camera confidently predicted an empty frame. Quiet animals can still be missed. |
| **Ambiguous** | Evidence is weak, the model's class score and similarity disagree, or the best combined explanations are too close. Keep the case open. |

<details>
<summary><strong>Decision order, thresholds and reference-bank sizes</strong></summary>

For sound, the system first checks near-silence. If one or more species pass their individual thresholds, it accepts the labels when novelty is at most 0.311 and marks them ambiguous otherwise. When no label passes, an animal-sound score of at least 0.05 permits a novelty check. High novelty then triggers the unfamiliar decision. The background head has its own 0.95 threshold. An animal score below the lower cut-off can also produce a noise decision.

The animal-sound head, sometimes called **biophony**, estimates whether an animal sound is present. A low threshold here simply lets a faint sound reach the next check. It does not mean that a 5% species score is enough to identify a bird.

| Classifier | Reference embeddings | Minimum photo confidence | Novelty cut-off, rounded |
| --- | ---: | ---: | ---: |
| Live audio | 4,551 | Per-species thresholds above | 0.311 |
| Caltech | 310 | 0.45 | 0.339 |
| SWG | 186 | 0.60 | 0.312 |
| iNaturalist | 171 | 0.80 | 0.381 |

The v2 and v3 audio banks contain 16,496 and 26,256 examples respectively. A reference bank stores features from training examples. It is separate from the network weights.

For a photo, a confident empty-frame prediction takes precedence. A frame that is both blurred and dark is treated cautiously. A high-novelty photo needs an empty probability below 0.5 to receive an unfamiliar flag. The photo checks also report overexposure and low contrast.

</details>

### Combining the evidence

The [fusion code](canopy/analysis/fusion.py) takes a weighted average for each label using only the models that know it. If a bird is absent from the photo vocabulary, the camera abstains for that label. A missing camera or microphone can also abstain. The report shows when the strongest predictions disagree.

- The interactive report uses saved audio macro-F1 and image accuracy as reliability weights. These are different metrics from different experiments. They are a practical weighting rule, and the final score should not be read as a calibrated probability.
- When a photo time is supplied, the app considers two-second sound windows overlapping the neighbourhood of that moment. It drops noise windows. A long recording with no timestamp uses an average that can dilute a short call.
- An ecological score scales the combined ranking. A low score can make a surprising match worth another look. The original audio and photo results remain visible.
- If the top two combined scores differ by less than 0.15, the result stays ambiguous. Otherwise the leading score must meet `min(0.5, 2 / number_of_labels)` for a known result. The remaining evidence can still support an unfamiliar, ambiguous or noise outcome.

The user-entered weather can explain noisy clips or warn about distorted calls. It cannot establish which animal called. For the implementation, compare [the local route](app/api.py) with [the browser report](app/web/src/lib/inference/report.ts).

## Discovery and review

Five neighbouring windows may capture one long call. Five different recordings with something similar are a better reason to investigate. That distinction is why the queue tracks unique recordings as well as individual windows.

1. The batch pipeline keeps unfamiliar sounds and ambiguous sounds with no suggested label, requiring an animal-sound score of at least 0.20 for grouping. The looser 0.05 threshold used for individual decisions does not automatically admit every weak clip to discovery.
2. [The clustering code](canopy/analysis/cluster.py) reduces centred embeddings to up to 16 principal components. HDBSCAN then looks for dense groups and leaves isolated observations unassigned. The base minimum is five for audio and three for images, increasing with the candidate count.
3. An audio group gets a warning when noise dominates weak animal evidence, the mean signal-to-noise estimate falls below 4 dB, or a single recording contains the whole group within a burst shorter than ten seconds.
4. Images are grouped separately by collection. Their ranking accounts for novelty, evidence against an empty frame, quality and recurrence.
5. The local reviewer can **Confirm**, **Reject** or **Investigate** an observation, add a correction and write down what they heard or saw. Review history is append-only. Retraining is a separate step.

<details>
<summary><strong>How a sound earns its place in the queue</strong></summary>

The [priority function](canopy/analysis/run.py) gives up to 35 points for novelty, 25 for animal-sound evidence and 10 for signal above background. A usable group adds five points plus up to 20 for recurrence across recordings. A likely artefact loses ten. A known match with ecological plausibility below 0.55 gains 25 points for a second look. An unfamiliar decision gains ten. The result is clipped to 0–100.

A score of 90 means that several reasons for review came together. Only a reviewer can judge whether the pattern merits fieldwork.

</details>

### What the published snapshot contains

The 21 December 2026 analysis processed 990 deduplicated labelled recordings, 20 unlabelled recordings, 400 ESC-50 clips and one field-video soundtrack. It also processed 606 Caltech, 200 SWG and 241 iNaturalist photos. The run took 387 seconds on the project machine.

| Decision | Two-second sound windows | Whole photographs |
| --- | ---: | ---: |
| Known | 116,777 | 581 |
| Potentially unfamiliar | 28,402 | 36 |
| Ambiguous | 37,798 | 315 |
| Noise / false detection | 75,651 | 115 |
| **Total** | **258,628** | **1,047** |

Of seven audio groups, two passed the automated artefact checks. All 21 image groups passed their automated checks. These numbers describe candidate groups. They say nothing by themselves about how many individual animals or species were present.

The [published overview data](https://beyond-the-canopy-alpha.vercel.app/data/_overview.json) covers the full analysis. To limit media downloads, the static export includes opening views for selected recordings and a queue snapshot of 150 sounds and 150 photos. The local server can serve media from the full indexed collection.

## Evaluation

### Why we kept the smaller sound model

We wanted the system to notice when it was out of its depth. Expanding the vocabulary improved some familiar species scores. It also made the model much more willing to assign an unfamiliar call to a known label.

| Audio run | WGH recordings, train / validation / test | Species | Self-supervised windows | Supervised windows |
| --- | --- | ---: | ---: | ---: |
| Original, 57 total | 29 / 1 / 27 | 5 | 10,781 | 7,141 |
| [v2, 485 total](models/audio_cnn_v2-inputs.csv) | 293 / 54 / 138 | 34 | 79,229 | 19,424 |
| [v3, 990 total](models/audio_cnn_v3-inputs.csv) | 621 / 133 / 236 | 63 | 156,586 | 29,229 |

The window columns describe two stages of training. The same window can participate in both stages, so adding them would overstate the amount of data. The very first run had just one Western Ghats validation recording. Later calibration used expanded validation data.

The fairest comparison available here scores both models on the same windows and the same five shared labels. On the **236-recording expanded test**, the [v3 comparison](models/audio_cnn_v3-compare.md) gave these results.

| Measure | Live audio model | v3 candidate |
| --- | ---: | ---: |
| Macro-F1 across the shared species | 0.389 | **0.457** |
| Noise rejected | **92.0%** | 91.0% |
| Held-out species windows flagged unfamiliar | **6.7%** | 0.1% |
| Known calls wrongly flagged unfamiliar | 1.4% | **0.1%** |
| Novelty AUROC, held-out versus known | **0.837** | 0.734 |

The macro-F1 difference was +0.068, with a recording-level bootstrap interval of +0.032 to +0.113 at 95%. The same v3 model scored 0.531 against the original model's 0.541 on the smaller 27-recording test. The choice of evaluation set matters.

The most important limitation is easy to miss in the table. Even the version we kept flagged only about **seven in every hundred** held-out windows as potentially unfamiliar. Reviewers should sample apparently ordinary clips as well, especially mixed calls. Even a quiet queue can hide a rare call.

<details>
<summary><strong>How to reconcile the other scores in the reports</strong></summary>

- **The [v2 comparison](models/audio_cnn_v2-compare.md)** used 138 test recordings and the original threshold settings. Shared-label macro-F1 rose from 0.411 to 0.455. Held-out flagging fell from 3.2% to 0.2%, and noise rejection fell from 96.1% to 92.6%.
- **The [threshold experiment](models/audio_cnn-openset.md)** held the original weights fixed. We chose the lowest animal-sound cut-off that rejected at least 95% of validation noise and kept known-call false alarms below 10%. Lowering the cut-off from 0.20 to 0.05 raised held-out flagging from 3.2% to 6.1% on the 138-recording test. Noise rejection dropped from 96.1% to 92.0%. The known-call false alarm rate rose from 0.8% to 1.4%.
- **The [v3 comparison](models/audio_cnn_v3-compare.json)** used the recalibrated versions on a larger, deduplicated test set. Its 6.7% result and the 6.1% result above have different denominators.
- **All-label scores** answer a harder question. The saved training reports give macro-F1 of 0.120 for the v2 vocabulary and 0.083 for v3. Many rare species have very few positive examples. These figures should not be compared directly with the five-label table.
- **Macro-F1** gives each evaluated species equal weight. **AUROC** measures how well a score ranks the two groups across thresholds. **Flag rate** counts how often the deployed rule actually raises an unfamiliar alert. A useful ranking can coexist with a poor alert rate.

The paired comparisons use 200 recording-level bootstrap resamples. The test sets have been examined across multiple model decisions. A new, geographically separate test collection would provide a stronger independent check.

</details>

### Camera traps and bird photographs

| Collection | Train / validation / test frames | Known-label accuracy | Macro-F1 | Unfamiliar AUROC |
| --- | --- | ---: | ---: | ---: |
| Caltech | 385 / 93 / 128 | 30.1% | 0.303 | 0.652 |
| SWG | 120 / 37 / 43 | 37.5% | 0.333 | 0.635 |
| iNaturalist | 171 / 46 / 24 | 45.8% | 0.503 | 0.774 |

The frame counts include held-out labels. Known-label accuracy excludes those frames. After filtering and adding crops, the saved runs used 310 Caltech training examples, 186 SWG examples including 91 crops, and 171 bird photos. The original Caltech classifier report records zero added box crops.

Each unfamiliar-image evaluation includes 80 images from other collections. Caltech also has five held-out deer photos and SWG has eleven held-out silver pheasant photos. The bird model has no within-collection held-out species. A camera or background change can therefore make an example look unfamiliar. These numbers cannot establish reliable recognition of rare birds in the field.

### Locating animals

The detector used 547 eligible frames with box or empty-frame evidence. Of those, 267 known-label training frames and 78 validation frames were used for fitting and threshold selection. Frames labelled as containing an animal but lacking usable boxes were left out.

| Detector test | Images | Expert boxes | AP at IoU 0.50 | Recall at the chosen threshold |
| --- | ---: | ---: | ---: | ---: |
| Known Caltech animals and empty controls | 78 | 67 | 0.338 | 31.3% |
| Known SWG animals and empty controls | 32 | 26 | 0.094 | 3.8% |
| Both collections, known set | 110 | 93 | 0.270 | 23.7% |
| Both collections, held-out species | 15 | 19 | 0.236 | 21.1% |

Intersection-over-union measures box overlap. AP summarises precision and recall as the score threshold moves. On the known test set, the predicted count was exactly right in 40% of frames. Only three known-set frames contained several animals. The count was right in one of those three. Treat the boxes as places to inspect, especially on SWG images.

### Does a second sensor help?

On [MammAlps](models/mammalps.json), 83 pairs were used for training, 15 for validation and 28 for testing. The majority-label baseline was 35.7%. Audio alone identified the top label correctly in 60.7% of test clips, video alone in 39.3%, and the weighted combination in 53.6%. The system marked 12 fused cases ambiguous and recorded two conflicts.

The benchmark weights came from validation accuracy, 0.60 for audio and 0.80 for video. All 15 validation pairs were deer examples, ten red deer and five roe deer. That is a poor basis for choosing weights for foxes, hares or wolves. With sound removed, the reported accuracy returned to 39.3%. With video removed, it returned to 60.7%. This is one reason the dashboard retains both individual results.

## The Ghost Population

Suppose a site records fewer calls after a recorder loses power for half the survey. A simple count suggests a decline. A field team also needs to know whether it had a fair chance to detect anything.

The separate [population module](canopy/ghost) works on an organiser-supplied synthetic dataset with **120 sites, 10 species, three regions and four survey waves**. Sixty calibration sites have reference occupancy. Sixty blind sites have no reference rows. The task measures presence at a site over time. It does not count individual animals.

<details>
<summary><strong>Input files, cleaning rules and the occupancy calculation</strong></summary>

| File under `datasets/ghost/` | Original rows | Purpose |
| --- | ---: | --- |
| `sites.csv` | 120 | Region, calibration or blind membership and visit costs |
| `species.csv` | 10 | Species groups, sensor suitability and conservation weights |
| `surveys.csv` | 5,864 | Effort, operating time, firmware, rain, noise and obstruction |
| `detector_outputs.csv` | 58,637 | Detection flags, scores and event counts |
| `habitat_by_wave.csv` | 492 | Habitat conditions and changes at each site |
| `reference_occupancy.csv` | 2,400 | Calibration truth for 60 sites × 10 species × 4 waves |

[Cleaning](canopy/ghost/clean.py) removed 104 duplicate survey rows, 1,037 duplicate detector rows and 12 duplicate habitat rows. It standardised identifiers, converted percentages and boolean flags, and marked impossible values missing. The 443 surveys with zero active minutes supplied no evidence of absence.

[The estimator](canopy/ghost/model.py) fits histogram-based gradient-boosted classifiers on calibration sites. One model sees the detector result and survey conditions. Another sees conditions alone. The difference between their log-odds measures how much evidence the detector contributed. Separate models estimate initial presence and changes between waves.

Four yes/no waves have 16 possible occupancy histories. The estimator scores all 16, then sums their probabilities to answer questions such as “How likely is it that the species was present at the start and absent at the end?” The [analysis runner](canopy/ghost/run.py) uses five folds grouped by site, with four sites per region held out in each fold. It then fits on all calibration sites for the blind predictions.

</details>

| Calibration-site result | Simple detection rule | Occupancy model |
| --- | ---: | ---: |
| Presence accuracy | 74.2% | 90.3% |
| Mean absolute error in regional change | 14.7 percentage points | 6.9 percentage points |
| Correct decline calls out of all decline calls | 5 of 8 | 5 of 5 |

There were **11 true regional declines**. The model called five correctly and missed six. Presence AUROC was 0.967 and loss-ranking AUROC was 0.934 on calibration data. These results cannot tell us the accuracy on the blind sites.

The [verification planner](canopy/ghost/run.py) chooses visits under a budget of 30 units with at least two sites per region. The saved plan spends all 30 units on 20 sites, with eight in the north, four in the centre and eight in the south. The [planner tests](tests/test_ghost.py) compare a small case with an exhaustive search.

## Local setup

Choose the shortest route for what you need.

| Goal | What you need |
| --- | --- |
| Check a personal recording or photo | [The hosted Analyse page](https://beyond-the-canopy-alpha.vercel.app/analyse) and a browser with WebAssembly |
| Read the implementation, run the core tests or build the interface | A source checkout and development tools. No field media required. |
| Rebuild a local review station | Media, metadata, trained weights, reference banks, the generated analysis tables and the web build |
| Run the population challenge | The Python environment and six organiser-supplied CSVs. The audio and image CNNs are independent of this task. |

### 1. Install the tools

Use Python 3.12, FFmpeg on your PATH, Git and a recent Node.js release such as 22.12 or later. The examples use PowerShell. From a terminal, clone the project and create an isolated environment.

```powershell
git clone https://github.com/hackhere/beyond-the-canopy.git
Set-Location beyond-the-canopy
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
ffmpeg -version
node --version
npm.cmd --prefix app/web ci
```

On Linux or macOS, use the environment's `.venv/bin/python` and `npm`. The [Python requirements](requirements.txt) list the recorded package versions. The neural network code uses PyTorch 2.11.0 and selects CUDA if available. CPU runs are supported and can take much longer. Check the device before committing to a full run.

```powershell
& $py -c "import torch; print(torch.__version__, 'CUDA' if torch.cuda.is_available() else 'CPU')"
& $py -m tests.test_core
npm.cmd --prefix app/web run build
```

The core suite checks deterministic splits, sound features, controlled noise mixing, ranking metrics, novelty, decision rules, fusion, bounding boxes and grouping. The habitat-specific checks run when the map is available. Building the interface alone does not create predictions.

### 2. Plan disk space and choose the data

The project machine used roughly 10.6 GiB under `datasets/`, including archive indexes and metadata. This excludes the Python environment, feature cache, model checkpoints, generated results and frontend dependencies. The downloader reserves **25 GB of free space** in addition to the current transfer. Leave room for temporary files and caches.

| Local folder | Approximate size at the recorded run |
| --- | ---: |
| `datasets/wgh/` | 9,054 MiB |
| `datasets/wgh-unlabelled/` | 161 MiB |
| `datasets/esc50/` | 842 MiB |
| `datasets/caltech/` | 284 MiB |
| `datasets/swg/` | 368 MiB |
| `datasets/inaturalist/` | 44 MiB |
| `datasets/mammalps/` | 54 MiB |
| `datasets/ecology/` | 74 MiB |
| `datasets/starter/` and `datasets/ghost/` | About 16 MiB together |

The raw data, original training checkpoints, embedding banks, local database and generated results are excluded from Git. The public site distributes browser inference files. The Python trainer and analysis pipeline use their own PyTorch checkpoint format.

### 3. Fetch metadata and build the archive indexes

Start in the project root. The first command obtains the species table, annotations, camera metadata, weather, land cover and other reference files. The second reads the archive directories using byte ranges, so it can retrieve selected members without fetching each full ZIP.

```powershell
& $py -m canopy.data.download metadata
& $py -m canopy.data.download index
& $py -m canopy.data.download esc50
```

**Choose the audio set before the next command.** To train a small reference model on the original recording list, use the 57-file option below in a fresh checkout before downloading the whole archive. For the expanded experiment, use the full collection.

<details>
<summary><strong>Option A · Retrieve the original 57 Western Ghats files</strong></summary>

After the index step, run this block from PowerShell. It calls the same archive extractor as the standard downloader. Existing files that match the expected size are skipped.

```powershell
@'
import json
from pathlib import Path
from canopy.data.download import D, extract, readcsv, run

members = json.loads((D / "wgh/members.json").read_text())
names = [r["file"] for r in readcsv(Path("models/audio_cnn-recordings.csv"))]
assert len(set(names)) == 57 and all(name in members for name in names)
run(names, lambda name: extract("wgh", members, name), 3)
'@ | & $py -
```

This recreates the list of field recordings. The original run used the files available at the time, and the current trainer has stricter overlap and source checks. A new training run can produce different scores. The default audio command reads **all complete indexed WGH files** in that checkout. It will also see any extra recordings already present.

</details>

<details>
<summary><strong>Option B · Retrieve the full labelled collection and the unlabelled sample</strong></summary>

```powershell
& $py -m canopy.data.download wgh
& $py -m canopy.data.download wgh-unlabelled --limit 20
```

The full labelled archive contains duplicate recordings. Use the frozen v3 manifest in [Training](#training) for the expanded experiment. The unlabelled archive contains 4,800 files, roughly 40.3 GB in the source ZIP. Keeping the limit at 20 avoids requesting the entire collection.

</details>

### 4. Prepare the other collections

```powershell
& $py -m canopy.data.images caltech
& $py -m canopy.data.images swg --per-class 40
& $py -m canopy.data.images inaturalist
& $py -m canopy.data.pairs
& $py -m canopy.data.status
& $py -m canopy.data.inventory
& $py -m canopy.data.audit
```

The photo scripts write a selection manifest for each collection. The iNaturalist API can return a different selection over time. The six supplementary Caltech frames are optional, so a new checkout can have 600 images where the recorded run had 606. Keep source credits with any new selection.

The default MammAlps command selects small paired examples from the official splits. The `--all` option requests all 6,135 benchmark pairs. It is unnecessary for the small experiment. To reproduce the Assam demonstration, save the original [Wikimedia Commons file](https://commons.wikimedia.org/wiki/File:Red-whiskered_bulbul_(Pycnonotus_jocosus)_in_Jorhat,_Assam_DSC_7193.webm) as `datasets/starter/video/jorhat-7193.webm`.

**Interrupted transfer?** Run `python -m canopy.data.resume --check` with the environment active to inspect jobs. Rerun an individual collection command to retry it. The unqualified resume command starts the standard jobs, including the full WGH selection, so avoid it during a deliberately small run. Logs go to `logs/`. The generated `datasets/STATUS.md` and `datasets/INVENTORY.md` describe the local checkout. A manifest entry alone does not prove that a file arrived.

## Training

Use a fresh working copy for experiments. Several default training commands write checkpoints and refresh metric reports under established names. Keep the published reports in Git and preserve existing local checkpoints separately before rerunning those names. The reference code does not download pretrained weights.

### Train a local review station

With the small reference collection or a separately prepared deduplicated set, the following sequence produces the default model names expected by the local API. The image classifiers must run before the detector because it reuses their camera split files.

```powershell
& $py -m canopy.train.audio
& $py -m canopy.train.image caltech
& $py -m canopy.train.image swg
& $py -m canopy.train.image inaturalist
& $py -m canopy.train.detector
```

The audio trainer normally uses 15 contrastive and 30 supervised epochs. For a quick wiring check you can use a small, separately named run such as `python -m canopy.train.audio --name audio_smoke --width 16 --ssl-epochs 1 --epochs 1 --steps 2`. Its scores have little scientific meaning. It still requires local input data.

**Check calibration before using new weights.** The prediction loader looks for a matching `<name>-openset.json` and applies its threshold overrides. The repository includes the historical calibration reports. They belong to the recorded models. Use a distinct experiment name or recalibrate against the matching validation data after retraining.

### Reproduce an expanded comparison

From an unmodified reference checkout with the full WGH and ESC-50 selections available, train under an unused name. The following run starts with random weights. It reads only the earlier split rule and recording assignments from the reference.

```powershell
& $py -m canopy.train.audio --name audio_experiment --split-from audio_cnn --inputs models/audio_cnn_v3-inputs.csv
```

- `--name` determines where the new model, reference bank, split and report are written.
- `--split-from` pins the grouping rule and salt. It checks overlapping files for movement and reports missing reference files. A full local split CSV takes priority over the compact 57-row fallback.
- `--inputs` supplies the frozen list **on the pinned-split path**. The trainer selects rows marked `ok`. Every accepted file must exist locally. The v3 list excludes 125 duplicate copies. The [v2 list](models/audio_cnn_v2-inputs.csv) reproduces the earlier selection of 485 recordings.
- `--unlabelled` is opt-in. Unlabelled recordings can contain species reserved for testing, so keep them out of a strict held-out experiment unless you have independently checked them.

A paired comparison needs **both** model checkpoints, both banks and both full window-level split files. The compact CSV alone is insufficient for rescoring. The two commands below recalibrate the experiment and compare it with a locally available reference.

```powershell
& $py -m canopy.analysis.recalibrate --name audio_experiment --test-split audio_experiment
& $py -m canopy.analysis.compare_audio --old audio_cnn --new audio_experiment
```

Pass the test split explicitly. The historical default for recalibration is `audio_cnn_v2`. The comparison checks that the split rules agree and that the original test recordings are still present. Review the resulting `-compare.md` alongside the JSON before considering a model switch.

### Generate the reports and start the server

```powershell
& $py -m canopy.data.duplicates
& $py -m canopy.data.inventory
& $py -m canopy.analysis.run
& $py -m app.api
```

The duplicate check uses the local `audio_cnn.pt` split rule and writes `datasets/wgh-duplicates.csv`. Running it after training lets the analysis skip duplicate recordings. It cannot undo leakage in a model already fitted to those files.

Open [the local dashboard](http://127.0.0.1:8765) or [the API explorer](http://127.0.0.1:8765/api/docs). The server listens on the computer's loopback interface. For frontend changes, leave it running and use `npm.cmd --prefix app/web run dev` in a second terminal. The Vite development server forwards API requests to port 8765.

<details>
<summary><strong>Optional benchmarks, population analysis and integration tests</strong></summary>

Run the following after supplying the relevant data. The MammAlps trainer writes its own two checkpoints and clip-level evaluation. The population run needs the six local organiser files. The integration suite expects real media, trained models and the generated outputs, including the population results.

```powershell
& $py -m canopy.train.mammalps
& $py -m canopy.ghost.run
& $py -m tests.test_ghost
& $py -m tests.test_api
```

The API tests cover indexed media, range selection, invalid inputs, live inference, reviews and paired reports. They use a temporary review database. The older Streamlit view can be started with `& .\.venv\Scripts\streamlit.exe run app/dashboard.py` once the local status and analysis files are present.

</details>

## Browser deployment

The same user interface has two execution paths. In a local installation, FastAPI runs PyTorch and returns the results. On the hosted site, the browser loads model files and runs ONNX Runtime Web in a background worker. Ordinary browsing does not require downloading all the models.

| Detail | Local installation | Hosted website |
| --- | --- | --- |
| New files | Sent to the local FastAPI process and processed in temporary storage | Decoded and analysed on the visitor's device |
| Inference | PyTorch, FFmpeg, Pillow | ONNX Runtime Web, WebAssembly, Web Audio, FFT.js and Canvas |
| Results | Generated from local media and indexed in SQLite | Previously exported results and selected media |
| Reviews | Persistent local history, notes, CSV and evidence reports | Private review history omitted. Saving stays local. |
| Habitat | Full local WorldCover tile | Smaller sampled map fetched without sending user coordinates |
| Input limits | 60 MiB per file | 60 MiB per file and up to 30 minutes of audio |

The interface accepts WAV, FLAC, MP3, OGG and M4A sound, plus JPG, JPEG and PNG images. Browser codec support varies. Quick check takes up to six files and reports them separately. If a compressed format fails, try a WAV version. Browser and Python results may differ slightly because of decoding, resizing and map sampling.

### Build the static version

A full export needs trained checkpoints, reference banks, the ecology inputs, local media and analysis outputs, including the Ghost Population results. Run the export from the project root after building the static interface. The export rebuilds the saved data folder, so keep original work outside that generated directory.

```powershell
& $py -m pip install onnx==1.24.0
npm.cmd --prefix app/web run build:static
& $py -m app.export_static
npm.cmd --prefix app/web run test:static
```

[The model exporter](app/export_inference.py) includes classification, class-specific reference distances and detector peaks in the ONNX files. It also writes a manifest, mel filter weights, a 32 kHz audio resampling filter, ecological lookup tables and a sampled habitat map. To refresh those assets alone, run `python -m app.export_inference` with the environment active.

[The snapshot exporter](app/export_static.py) saves selected read-only API responses and media under `app/web/dist-static/`. It writes an empty review list. Published weights and reference features are downloadable. Keep local secrets, hosting credentials, original archives and the private review database out of any deployment.

[The browser regression test](app/web/tests/analyse-static.mjs) needs Chrome and the exact sample files named in the script. It runs the built site through an isolated local server, exercises a failed model download and retry, checks unrelated and paired reports, tests the two trap collections and rejects malformed input. It also checks network requests. Its expected species and counts belong to the recorded checkpoints.

For one reproducible check, the nearly five-minute `WGH_0001_001_20181128_065000.flac` produced 298 windows with the live model. Both the Python run and the Chrome run counted 294 known and four ambiguous. Agreement on this example checks the implementation. It does not validate every predicted bird.

## Developer reference

### Where to look in the code

| Path | Responsibility |
| --- | --- |
| [app/web/src/pages](app/web/src/pages) | React pages for recordings, photos, discovery, review, trends, results and personal analysis |
| [app/web/src/lib/inference](app/web/src/lib/inference) | Browser sound features, image resizing, detector boxes, model worker and combined report |
| [app/api.py](app/api.py) | FastAPI routes, local inference, indexed media, review history and evidence exports |
| [canopy/common.py](canopy/common.py) · [canopy/nets.py](canopy/nets.py) | Shared paths, signal preparation, quality checks, architecture, augmentation and training loop |
| [canopy/data](canopy/data) | Source URLs, downloads, archive extraction, image and pair manifests, audits and duplicate checks |
| [canopy/train](canopy/train) | Baselines, audio CNNs, photo CNNs, detector and paired benchmark |
| [canopy/analysis](canopy/analysis) | Model loading, novelty, threshold selection, clustering, ecology, habitat, fusion and scoring |
| [canopy/ghost](canopy/ghost) | Survey cleaning, occupancy inference, trend estimates and visit planning |
| [models](models) · [evaluation audit](docs/AUDIT.md) | Historical metrics, learning curves, recording lists, comparisons and known limitations |
| [tests](tests) | Python logic, integration and planning tests |

The frontend uses React, TypeScript, Vite, Tailwind CSS and Apache ECharts. Python dependencies include NumPy, pandas, Pillow, scikit-learn, PyTorch, FastAPI and Uvicorn. See [package.json](app/web/package.json), [the npm lockfile](app/web/package-lock.json) and [requirements.txt](requirements.txt) for the exact dependency record.

<details>
<summary><strong>Generated files and useful local API routes</strong></summary>

| Path | What you will find |
| --- | --- |
| `datasets/<source>/` | Media, metadata, manifests and original source credits for that collection |
| `models/<name>.pt` | Weights and architecture configuration |
| `models/<name>-bank.npz` | Reference embeddings and identifiers used for nearest examples |
| `models/<name>-split.csv` | Per-window or per-image evaluation assignments |
| `models/<name>-openset.json` | Optional threshold overrides and their evaluation |
| `outputs/audio_events.csv`, `outputs/image_events.csv` | Per-observation decisions, scores, quality checks and reasons |
| `outputs/clusters.csv`, `outputs/image_clusters.csv` | Recurring patterns and artefact checks |
| `outputs/fusion.json`, `outputs/mammalps_events.csv`, `outputs/summary.json` | Paired example, benchmark predictions and overall counts |
| `outputs/ghost/` | Cleaning log, presence estimates, trends, regions, conditions, visit plan and summary |
| `cache/` | Rebuildable spectrograms, extracted frames, embedding candidates and the web index |
| `reviews/reviews.sqlite` | Private review history. Back this up separately. |

| Local endpoint | Purpose |
| --- | --- |
| `GET /api/overview`, `GET /api/inventory` | Analysis totals and available collections |
| `GET /api/recordings`, `GET /api/images` | Browse indexed observations |
| `GET /api/audio/{file}`, `GET /api/spectrogram/{file}` | Listen to or inspect a recording |
| `GET /api/clusters`, `GET /api/image-clusters`, `GET /api/queue` | Explore groups and review candidates |
| `POST /api/analyse`, `POST /api/analyse/combined` | Submit one file or a combined multipart form to the local process |
| `GET /api/reviews`, `POST /api/reviews`, `GET /api/reviews.csv` | Read, append and export review decisions |
| `GET /api/report`, `GET /api/ghost`, `GET /api/ghost/presence` | Evidence reports and population analysis |

</details>

### Troubleshooting

| Symptom | What to check first |
| --- | --- |
| The website opens with no local observations | Check that the event CSVs exist under `outputs/`. Run the analysis before starting the API. |
| The trainer cannot find `members.json` | Run the archive index step. A folder of FLACs alone lacks the size checks used by the loader. |
| The downloader pauses even with some free space | Check the 25 GB reserve and the size of the next transfer. Resume the same job after making room. |
| A pinned run reports missing files | Compare the accepted filenames in its input CSV with the local media. Avoid changing the split to make the error disappear. |
| The browser cannot load a model | Check that the static export contains the manifest, all five ONNX files and the WebAssembly asset. A frontend build alone is incomplete. |
| A clip sounds different from its predicted species | Check the time window, overlapping callers, the model's species list and the nearest examples. Record the disagreement in the local review queue. |
| The population page has no results | Supply the six source tables locally and run `python -m canopy.ghost.run` before exporting the site. |

## What would make this more useful in the field?

The next useful test is to hold out **entire recording sites**, then ask a reviewer to inspect a mix of high-priority cases and randomly sampled ordinary clips. That would tell us both how many useful observations rise to the top and how many the system quietly misses. More examples of rare calls, empty frames and groups of animals would also address failures we can already see in the reports.

One last practical tip. **Listen to a few seconds on either side of a flagged call.** The part that explains the sound may sit just outside the window the model saw.
