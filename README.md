# t11-small-models
Track 11 - small (about 1.7B) model fine-tuning on my own datasets, to power the writing and agent work of the portfolio tracks.

Day 9 note (2026-12-27): label calibration attempt on SmolLM2-135M CPU. Tuned raw argmax accuracy 0.32 / macro recall 0.358; calibrated (threshold sweep on val) accuracy 0.59 / macro recall 0.402; TF-IDF + logistic baseline 0.54 / 0.383. Served path: day 6 overlap sentence picker + calibrated label. See day09/.
