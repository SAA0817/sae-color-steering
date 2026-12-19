# Offline statistical review

Audited full-mask and equal-count statistical review.

Requires Python and NumPy only. Run `python -B recalculate.py`. Optimized -O mode is rejected. No model, network, account or GPU is used.

Data dictionary: P1 stores measured insertion effects, ranked feature IDs and all actually selected feature effects. Selection holds three by 1000 empirical choices per color. P2 matrices store unedited-minus-edited target margins and frozen token counts. Equal-count matrices are independently rebuilt from three within-scene draws before metrics. Scene IDs and colors pair all tables.

The script verifies SHA256SUMS and reconstructs image-first G1/G2 with 10000 paired scene resamples, plus empirical reselection absolute differences and finite-dictionary variance. Final mode checks equal-count estimates and paired intervals against audited summaries. It does not train, generate model outputs or rematch features. Tables are conditional on measured effects and fixed selections. Three dictionaries do not define a training-seed population.

SHA256SUMS is an integrity manifest, not a signature or proof of origin. File checksums cannot establish scientific validity.
