# Results board (updated 24 December 2026)

All numbers are **local** unless marked: DSEC labelled windows, EPE in px, lower is better. No test-server score exists
for our method. Add rows with `scripts/evaluate.py --csv` and `scripts/collect_results.py`. Each test's rules, written
beforehand, are in [PROTOCOL.md](PROTOCOL.md) under the code given here.

Sets: **day** = zurich_city_05_b + 11_c. **night** = 09_a, 10_a, 10_b (some tests add 01_a, or drop 10_a; see notes).

## Published test-server numbers (their papers)
| method | test EPE | night test recording 12_a |
|---|---|---|
| Guo et al. 2025 | 1.78 | 1.92 |
| Paredes-Valles et al. 2023 | 2.33 | 2.72 |
| MotionPriorCMax 2024 | 3.20 | 8.33 |
| ours | not submitted | - |

## Full networks, local (G0, B1)
| network | day | night (300 windows incl. 01_a) | note |
|---|---|---|---|
| Guo et al., public weights | 1.70 (100 windows) | 1.72 | best |
| MPCM, official weights | 1.73 (1212) | 21.18 | fails on flicker |
| ours, unmarked, continuation of an interrupted run (B1) | 1.85 (1212) | 1.96 | target below 1.73 not met |
| ours, marked, full run (F1) | unfinished | - | 3.31 at epoch 11 of 100, then stopped |
| MPCM, our own full run | never completed | - | |

## Repairing MPCM's network on unlabelled night data (G1; 3 seeds, 1000 steps)
| adapted with | night | day | night rule | day rule (at most 1.10x) |
|---|---|---|---|---|
| nothing | 23.06 | 1.75 | - | - |
| MPCM's own loss | 51.09 | 2.44 | fails | fails |
| BatchNorm refresh only | 34.88 | 2.17 | fails | fails |
| ours, unmarked | 2.06 | 2.90 | passes | fails |
| ours, marked | 2.01 | 2.03 | passes | fails (1.16x) |

Adaptation and evaluation recordings come from the same city and camera.

## Polarity vs no polarity (G2; 5 paired seeds, 4,500 steps)
| loss | day | night (60 windows of 09_a, 10_b) |
|---|---|---|
| unmarked | 3.84 | 2.58 |
| marked | 3.23 | 1.96 |

Marked better in 5 of 5 seeds on both. Adopted.

## Only the loss changed (K1, K2; 4,500 steps, seeds 0-2; night = 09_a, 10_b, 300 windows)
| loss | day | night |
|---|---|---|
| sharpness (MPCM focus) | 6.72 | 53.32 |
| ours, marked | 3.01 | 1.74 |
| sharpness + 16 px pooling + flow TV 1 | 5.97 | 3.46 |
| ours, marked + 16 px pooling + flow TV 1 | 6.82 | 4.16 |
| sharpness + pooling + TV + brightness term (seed 0) | 10.12 | 7.33 (collapsed) |
| ours + pooling + TV + brightness term (seed 0) | 11.72 | 8.70 (collapsed) |

The three pre-set predictions of K2 were all **not met**. Pooling with light smoothing removes most of the sharpness
loss's night failure. A first attempt with TV weight 10 collapsed to zero flow and was discarded.

## Cause of the night failure (FL1, J1)
100 Hz share of a tile's event timing predicts MPCM failure (area under curve 0.81). Intervention on 30 windows:

| network | as recorded | 100 Hz removed | equal jitter, 100 Hz kept |
|---|---|---|---|
| MPCM official | 19.15 | 7.89 | 18.62 |
| ours | 2.23 | 2.31 | 2.29 |

## Which flow does each loss prefer? (M1; 20 failing night windows)
| comparison | result |
|---|---|
| MPCM loss: wrong official flow over the same flow with truth pasted in | prefers the wrong one in 16/20 |
| our loss: truth pasted in over the official flow | prefers truth in 20/20 |
| our loss: our network over our network with truth pasted in | still prefers our network in 19/20: ours is not exact either |

## Refuted or dropped
| test | idea | outcome |
|---|---|---|
| T1, T1b | our loss picks truth more reliably than MPCM's on validation windows | not supported |
| S1, S2 | mix two networks tile by tile using our score | failed on fresh recordings (4.96 vs 2.60 for the best single network in the worst pair) |
| V1 | source-side visibility weighting | worse: 6.36 vs 3.84 |
| N1, N2 | random noise causes the MPCM failures | not established / refuted |

## Unfinished
P1 / P1b (corrected MPCM loss, 5 seeds each): only seed 0 of each ran (day 4.74 and 5.41; 74.7 on night for P1).
V1 anchor-margin comparison: seed 0 only.

## What may be claimed
| claim | status |
|---|---|
| Removing the 100 Hz rhythm cuts the MPCM network's error | supported |
| Our loss repairs that network at night without labels | supported for night; day cost above our limit |
| Sharpness-only training fails on flicker | only **without** output smoothing |
| Other self-supervised methods fail at night | **false**: Guo's network does not |
| We beat the state of the art | **no** |
