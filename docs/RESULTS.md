# Results board (updated 2026-12-23)

All numbers are **local**: DSEC labelled windows, EPE in px, lower is better. No DSEC test-server score exists yet.
`val` = zurich_city_05_b + 11_c (day). `night` = flickering night sequences with labels (09_a, 10_a, 10_b) that are not in any
training set used here. Add rows with `scripts/evaluate.py --csv` and `scripts/collect_results.py`.

## Published DSEC test server (their papers)
| method | test EPE | night test sequence 12_a |
|---|---|---|
| Guo et al. 2025 | 1.78 | 1.92 |
| Paredes-Valles et al. 2023 | 2.33 | 2.72 |
| MotionPriorCMax 2024 | 3.20 | 8.33 |
| ours | not submitted | - |

## 1. Full networks, local
| network | val | night | note |
|---|---|---|---|
| Guo et al. (public weights) | 1.70 (100) | 1.72 (300*) | **best today** |
| MotionPriorCMax (official weights) | 1.73 (1212) | 21.18 (300*) | fails on flicker |
| ours, previous loss (B1) | 1.85 (1212) | 1.96 (300*) | |
| ours, marked loss, full run (F1) | pending | pending | |

\* night set here also includes zurich_city_01_a (16 of 300 windows).

## 2. Repairing the MPCM network on unlabelled night data (G1, 3 seeds, 1000 steps)
| adapted with | night | day val | night rule | day rule (<= 1.10x) |
|---|---|---|---|---|
| nothing | 23.06 | 1.75 | - | - |
| MPCM's own loss | 51.09 | 2.44 | fails | fails |
| BatchNorm refresh only | 34.88 | 2.17 | fails | fails |
| ours, unmarked | 2.06 | 2.90 | passes | fails |
| ours, marked | 2.01 | 2.03 | passes | **fails (1.16x)** |

## 3. Polarity (marked) vs previous loss (G2, 5 paired seeds, 4500-step proxy)
| loss | val | night |
|---|---|---|
| previous | 3.84 | 2.58 |
| marked | **3.23** | **1.96** |
Marked wins in 5/5 seeds on both.

## 4. 100 Hz lamp flicker is the cause (J1, equal jitter)
| network | as recorded | rhythm erased | rhythm kept |
|---|---|---|---|
| MPCM official | 19.15 | 7.89 | 18.62 |
| ours | 2.23 | 2.31 | 2.29 |

## 5. Loss comparison, same network and training (K1, still running)
Seed 0 only: MPCM focus 5.36 val / 48.72 night; ours marked 2.98 / 1.73 (night = 09_a, 10_b).
The "Guo-style" arms of K1 were **invalid** (flow smoothing applied without Guo's 16 px pooling made every network predict
zero motion) and were stopped. There is no faithful re-training of Guo's loss yet; their training code is not public.

## What we may and may not claim
| claim | status |
|---|---|
| Sharpness-only training breaks on flicker; our loss does not | supported (networks tested: MPCM) |
| Our loss repairs that network without labels | night yes; day cost above our own limit |
| "Other self-supervised methods fail at night" | **false**: Guo's network does not |
| We beat the state of the art | **no** |
