# Audio open-set recalibration

Model audio_cnn_v3@f99378b1. Rule: lowest cut-off with validation noise rejection >= 95% and known false alarms < 10% (no cut-off met it; kept the current one).
Animal-sound cut-off 0.9 -> 0.9.

## Validation sweep (536 recordings)

| cut-off | held-out flagged | held-out called noise | known correct | known false alarm | noise rejected | other species flagged | unannotated flagged |
|---|---|---|---|---|---|---|---|
| 0.2 | 0.000 | 0.002 | 0.949 | 0.001 | 0.911 | 0.000 | 0.007 |
| 0.1 | 0.000 | 0.002 | 0.949 | 0.002 | 0.906 | 0.000 | 0.009 |
| 0.05 | 0.000 | 0.002 | 0.949 | 0.002 | 0.894 | 0.000 | 0.011 |
| 0.03 | 0.000 | 0.002 | 0.949 | 0.002 | 0.891 | 0.000 | 0.013 |
| 0.02 | 0.000 | 0.002 | 0.949 | 0.002 | 0.885 | 0.000 | 0.014 |
| 0.01 | 0.000 | 0.002 | 0.949 | 0.003 | 0.862 | 0.000 | 0.016 |

## Test (222 recordings + ESC-50 fold 5), scored once

| measure | before | after |
|---|---|---|
| known species F1 (average) | 0.091 | 0.091 |
| noise rejected | 0.910 | 0.910 |
| held-out species flagged unfamiliar | 0.002 | 0.002 |
| held-out not forced into a known name | 0.119 | 0.119 |
| known calls wrongly flagged unfamiliar | 0.000 | 0.000 |
| known calls wrongly called noise | 0.005 | 0.005 |
