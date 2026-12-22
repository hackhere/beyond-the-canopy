# audio_cnn_v3 vs audio_cnn

Split {'mode': 'site-day', 'salt': 1} (pinned). Shared classes: gyhcaf1, rewbul, kerlau2, insbab1, whbsho3. Held-out species: barfly1, grejun2, lblwar1.

## A: original 27 test recordings

Recordings 27; windows by truth group: {'unannotated': 3384, 'known': 3510, 'other annotated': 630, 'held-out': 294, 'mixed': 228, 'noise': 285}

| metric | old | new |
|---|---|---|
| known macro-F1 (shared classes) | 0.541 | 0.531 |
| noise rejection | 0.863 | 0.849 |
| held-out flagged potentially unfamiliar | 0.031 | 0.007 |
|   same, old definition (held-out + mixed) | 0.021 | 0.004 |
| held-out not forced into known | 0.207 | 0.102 |
| known calls flagged unfamiliar (false alarm) | 0.004 | 0.001 |
| known calls rejected as noise | 0.005 | 0.007 |
| unknown AUROC (held-out vs known) | 0.815 | 0.696 |

Macro-F1 change new - old: -0.014 (95% recording bootstrap -0.056 to +0.022; new worse in 74% of resamples).

| class | old F1 | new F1 |
|---|---|---|
| gyhcaf1 | 0.838 | 0.841 |
| rewbul | 0.795 | 0.705 |
| kerlau2 | 0.518 | 0.580 |
| insbab1 | 0.013 | 0.000 |
| whbsho3 | - | - |

Mixed known + held-out windows: known old 0.987 / new 0.965; potentially unfamiliar old 0.009 / new 0.000; noise / false detection old 0.000 / new 0.000; ambiguous old 0.004 / new 0.035

## B: expanded 236 test recordings

Recordings 236; windows by truth group: {'unannotated': 46903, 'known': 7194, 'other annotated': 6668, 'held-out': 1401, 'mixed': 242, 'ESC animal': 277, 'noise': 877}

| metric | old | new |
|---|---|---|
| known macro-F1 (shared classes) | 0.389 | 0.457 |
| noise rejection | 0.920 | 0.910 |
| held-out flagged potentially unfamiliar | 0.067 | 0.001 |
|   same, old definition (held-out + mixed) | 0.058 | 0.001 |
| held-out not forced into known | 0.334 | 0.121 |
| known calls flagged unfamiliar (false alarm) | 0.014 | 0.001 |
| known calls rejected as noise | 0.018 | 0.006 |
| unknown AUROC (held-out vs known) | 0.837 | 0.734 |

Macro-F1 change new - old: +0.068 (95% recording bootstrap +0.032 to +0.113; new worse in 0% of resamples).

| class | old F1 | new F1 |
|---|---|---|
| gyhcaf1 | 0.651 | 0.826 |
| rewbul | 0.769 | 0.772 |
| kerlau2 | 0.437 | 0.615 |
| insbab1 | 0.026 | 0.005 |
| whbsho3 | 0.062 | 0.070 |

Mixed known + held-out windows: known old 0.988 / new 0.967; potentially unfamiliar old 0.008 / new 0.000; noise / false detection old 0.000 / new 0.000; ambiguous old 0.004 / new 0.033
