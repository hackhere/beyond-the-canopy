# Data sources and download scope

Refresh `STATUS.md` with `python -m canopy.data.status`. `python -m canopy.data.inventory` writes `INVENTORY.md` (complete and partial files, folder sizes and examples per split). Each `available.csv` lists completed items in its own collection. A manifest is a download plan. Check the underlying files before using it. Keep the original licence and credit information with all exports. The scope below reflects what the download jobs request, not a claim that every transfer has finished.

## Running or resuming

In PowerShell from the repository root run `python -m canopy.data.resume --check` for live worker status or `python -m canopy.data.resume` to resume unfinished standard jobs. The script skips matching active Python commands and logs progress in `logs/`. Keep the terminal open for any new transfers it starts. Avoid concurrent copies of the same job. All downloaders use the standard library, skip finished files and check available disk space before new transfers. Incomplete byte transfers end with .part. If a job reports errors, rerun the same command to retry missing files. The ZIP member fetcher validates uncompressed lengths and CRCs. Only download sources when their conditions fit your use.

```powershell
python -m canopy.data.download metadata
python -m canopy.data.download index
python -m canopy.data.download wgh
python -m canopy.data.download wgh-unlabelled --limit 20
python -m canopy.data.download esc50
python -m canopy.data.images caltech
python -m canopy.data.images inaturalist
python -m canopy.data.images swg --per-class 40
python -m canopy.data.pairs
python -m canopy.data.status
```

Run the metadata and index commands first on a fresh checkout. The standard jobs include 20 unlabelled recordings. Omit the limit for all 4,800 files. Run `python -m canopy.data.pairs --all` for all 6,135 audiovisual pairs from MammAlps benchmark 1. This excludes the full raw-video collection. The image scripts accept `--per-class`. These options overwrite the requested selection CSV and preserve downloaded media. Stop or finish the matching worker first.

## Collections

| Folder | Original source and credit | Use and scope |
|---|---|---|
| wgh | Vijay Ramesh et al., [Western Ghats soundscapes](https://zenodo.org/records/16881041), CC BY 4.0 | Target all 1,115 expert-labelled FLACs, 9.5 GB. The annotations include 30,324 rows. Keep the 22 unresolved codes out of species targets. Faint or omitted calls make unmarked intervals unreliable noise controls. Preserve a site-level test subset. |
| wgh-unlabelled | Same Zenodo release | Index of the 40.3 GB unlabelled collection. Keep validation sites separate from self-supervised fitting. |
| esc50 | Karol J. Piczak, [ESC-50](https://github.com/karolpiczak/ESC-50), 2015 | Target all 2,000 WAV files, prioritizing 12 environmental categories. ESC-50 uses CC BY-NC 3.0. Only the ESC-10 subset uses CC BY 3.0. Check individual credits in LICENSE. Preserve source groups. |
| caltech | Beery, Van Horn and Perona, [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), ECCV 2018 | 600 selected images across six labels from the US, image labels, official splits and boxes. One frame per sequence. The original 105 GB image archive is separate. The original training run also used six supplementary photos when available. |
| swg | Saola Working Group, [Northern and Central Annamites Camera Traps 2.0](https://lila.science/datasets/swg-camera-traps), 2021 | Target 200 public images from five categories in Laos and Vietnam. The manifest includes pixel boxes in x, y, width, height format. Empty controls are included. The original collection exceeds two million images. Both camera datasets use CDLA Permissive 1.0. The image manifests are modified subsets. Keep the agreement and source credits. |
| inaturalist | [iNaturalist API](https://www.inaturalist.org/pages/developers) | 241 research-grade candidate photographs across six Indian bird species. One CC0 or CC BY photo per observation. See per-image attribution, author, licence and URL in manifest.csv. Search results favor popular observations. These are field photos. Keep them separate from camera-trap results. |
| mammalps | Gabeff et al., [MammAlps](https://zenodo.org/records/15588220), CVPR 2025, CC BY-NC 4.0 | All three official benchmark 1 split CSVs. Target 126 small clip/audio pairs sampled by species and split. Short and small clips are overrepresented. Swiss mammal labels describe the visible subject and do not prove a vocalization. The 87.9 GB complete archive is separate. |
| ecology | [GBIF occurrence search](https://techdocs.gbif.org/en/openapi/) | One 300-record regional bird query, not the whole database. Keep per-record licences, dataset identifiers and publisher credits. Treat observation effort as uneven. Use a GBIF download DOI for research publication. |
| ecology | [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api) | 2020 Ooty and July 2018 to January 2021 regional Western Ghats daily weather. The WGH coordinates approximate both study areas. This is modelled context, not site-specific measurements. Credit Open-Meteo and underlying providers. |
| ecology | Zanaga et al., [ESA WorldCover 2021 v200](https://esa-worldcover.org/en/data-access), CC BY 4.0 | Requested the N09E075 map tile covering Ooty and the broader study region. Use after the TIFF has finished downloading. Land cover is a snapshot from 2021. |

The optional [Assam example](https://commons.wikimedia.org/wiki/File%3ARed-whiskered_bulbul_%28Pycnonotus_jocosus%29_in_Jorhat%2C_Assam_DSC_7193.webm) is a field video by JyotiPN, licensed CC BY-SA 4.0. To reproduce the paired demonstration, save the original WebM as `datasets/starter/video/jorhat-7193.webm`. Do not combine unrelated field recordings and photographs into fabricated observations.

## Account-restricted or unbounded sources

- [BirdCLEF 2024 on Kaggle](https://www.kaggle.com/competitions/birdclef-2024/data) requires a signed-in account and competition rule acceptance. The unauthenticated data request returned HTTP 401. No competition data was downloaded. Some Western Ghats recordings were used in that competition's test set. Exclude overlap in formal evaluations.
- [Xeno-canto](https://xeno-canto.org/account) requires an API key for API searches. No key was available. Check reuse conditions per recording before use. Never put a private key in the repository.
- GBIF, iNaturalist, weather and habitat products use regional selections. Full global copies and all raw camera-trap and video archives exceed local capacity. The download scripts generate local manifests and archive indexes.
