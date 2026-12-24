| benchmark | n | base | tuned | diff (pts) | 95% CI (pts) | p |
|---|---|---|---|---|---|---|
| **all (primary)** | 200 | 93.0 | 95.0 | +2.0 | [-2.0, +6.0] | 0.454 |
| gsm8k | 50 | 100.0 | 96.0 | -4.0 | [-10.0, +0.0] | 1.000 (Holm) |
| math500 | 50 | 96.0 | 98.0 | +2.0 | [-4.0, +10.0] | 1.000 (Holm) |
| arc_challenge | 50 | 100.0 | 100.0 | +0.0 | [+0.0, +0.0] | 1.000 (Holm) |
| logiqa | 50 | 76.0 | 86.0 | +10.0 | [-2.0, +22.0] | 0.906 (Holm) |

Test: exact McNemar, paired by problem; CI: bootstrap over problems.
