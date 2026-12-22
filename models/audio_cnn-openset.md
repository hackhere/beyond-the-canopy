# Audio open-set recalibration

Model audio_cnn@c6f3c956. Rule: lowest cut-off with validation noise rejection >= 95% and known false alarms < 10%.
Animal-sound cut-off 0.2 -> 0.05.

## Validation sweep (536 recordings)

| cut-off | held-out flagged | held-out called noise | known correct | known false alarm | noise rejected | other species flagged | unannotated flagged |
|---|---|---|---|---|---|---|---|
| 0.2 | 0.103 | 0.545 | 0.684 | 0.048 | 0.981 | 0.041 | 0.049 |
| 0.1 | 0.142 | 0.503 | 0.684 | 0.070 | 0.973 | 0.072 | 0.088 |
| 0.05 | 0.183 | 0.462 | 0.684 | 0.090 | 0.958 | 0.103 | 0.125 |
| 0.03 | 0.217 | 0.428 | 0.684 | 0.106 | 0.952 | 0.122 | 0.150 |
| 0.02 | 0.240 | 0.405 | 0.684 | 0.114 | 0.947 | 0.136 | 0.171 |
| 0.01 | 0.284 | 0.362 | 0.684 | 0.125 | 0.927 | 0.159 | 0.203 |

## Test (138 recordings + ESC-50 fold 5), scored once

| measure | before | after |
|---|---|---|
| known species F1 (average) | 0.411 | 0.411 |
| noise rejected | 0.961 | 0.920 |
| held-out species flagged unfamiliar | 0.032 | 0.061 |
| held-out not forced into a known name | 0.328 | 0.328 |
| known calls wrongly flagged unfamiliar | 0.008 | 0.014 |
| known calls wrongly called noise | 0.025 | 0.015 |
