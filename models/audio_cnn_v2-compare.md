# audio_cnn_v2 vs audio_cnn

Split {'mode': 'site-day', 'salt': 1} (pinned). Shared classes: gyhcaf1, rewbul, kerlau2, insbab1, whbsho3. Held-out species: barfly1, grejun2, lblwar1.

## A: original 27 test recordings

Recordings 27; windows by truth group: {'unannotated': 3384, 'known': 3510, 'other annotated': 630, 'held-out': 294, 'mixed': 228, 'noise': 285}

| metric | old | new |
|---|---|---|
| known macro-F1 (shared classes) | 0.541 | 0.551 |
| noise rejection | 0.930 | 0.905 |
| held-out flagged potentially unfamiliar | 0.007 | 0.000 |
|   same, old definition (held-out + mixed) | 0.006 | 0.002 |
| held-out not forced into known | 0.207 | 0.095 |
| known calls flagged unfamiliar (false alarm) | 0.001 | 0.001 |
| known calls rejected as noise | 0.012 | 0.006 |
| unknown AUROC (held-out vs known) | 0.815 | 0.729 |

Macro-F1 change new - old: +0.007 (95% recording bootstrap -0.019 to +0.034; new worse in 34% of resamples).

| class | old F1 | new F1 |
|---|---|---|
| gyhcaf1 | 0.838 | 0.841 |
| rewbul | 0.795 | 0.748 |
| kerlau2 | 0.518 | 0.614 |
| insbab1 | 0.013 | 0.000 |
| whbsho3 | - | - |

Mixed known + held-out windows: known old 0.987 / new 0.961; potentially unfamiliar old 0.004 / new 0.004; noise / false detection old 0.004 / new 0.000; ambiguous old 0.004 / new 0.035

## B: expanded 138 test recordings

Recordings 138; windows by truth group: {'unannotated': 27118, 'known': 7163, 'other annotated': 3311, 'held-out': 1010, 'mixed': 242, 'ESC animal': 277, 'noise': 877}

| metric | old | new |
|---|---|---|
| known macro-F1 (shared classes) | 0.411 | 0.455 |
| noise rejection | 0.961 | 0.926 |
| held-out flagged potentially unfamiliar | 0.032 | 0.002 |
|   same, old definition (held-out + mixed) | 0.026 | 0.002 |
| held-out not forced into known | 0.328 | 0.116 |
| known calls flagged unfamiliar (false alarm) | 0.008 | 0.000 |
| known calls rejected as noise | 0.025 | 0.005 |
| unknown AUROC (held-out vs known) | 0.829 | 0.752 |

Macro-F1 change new - old: +0.046 (95% recording bootstrap +0.009 to +0.084; new worse in 2% of resamples).

| class | old F1 | new F1 |
|---|---|---|
| gyhcaf1 | 0.750 | 0.811 |
| rewbul | 0.800 | 0.787 |
| kerlau2 | 0.458 | 0.594 |
| insbab1 | 0.045 | 0.021 |
| whbsho3 | 0.000 | 0.063 |

Mixed known + held-out windows: known old 0.988 / new 0.963; potentially unfamiliar old 0.004 / new 0.004; noise / false detection old 0.004 / new 0.000; ambiguous old 0.004 / new 0.033
