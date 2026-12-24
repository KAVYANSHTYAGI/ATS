# Proofs

| File | Question it answers |
|---|---|
| [1_properness.md](1_properness.md) | Why does the true motion get the best anchored score? Where do sharpness scores fail? |
| [2_noise.md](2_noise.md) | Can dense random noise make a sharpness score prefer wrong motion? |
| [3_flicker.md](3_flicker.md) | What does lamp flicker do to each score? |
| [4_polarity_and_anchoring.md](4_polarity_and_anchoring.md) | What does adding polarity change? Does "anchoring" explain robustness? (mostly no) |

Read the status table at the top of each file first: it separates proved, false and unexplained statements.
Cautions: citations marked [CHECK] were written from memory and must be verified before use; the small scripts in
`scripts/` check formulas on synthetic data and say nothing about DSEC; some paths in the text refer to a temporary
folder on the original machine; theorem letters such as K1 in file 3 are not the experiment K1 in the lab notebook.
The word "ATS" means the anchored transport score.
