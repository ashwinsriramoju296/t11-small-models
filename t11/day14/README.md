# Track 11 Day 14 - class-balanced numpy feature classifier

Date: 2027-01-01. Owner: Ashwin Sriramoju. Repo: t11-small-models.

## What this day does

One real CPU experiment. No GPU. No torch, transformers, unsloth or any large package. numpy only. The feature-classifier path (TF-IDF + logistic regression) on PubMedQA, with class-balanced per-class weights and a confidence band that routes low-confidence rows to "maybe". Calibration on a held-out fold only, never on val or test.

## Data

Source: PubMedQA ori_pqal.json (1000 records). Splits: train 702 / cal_fold 99 / val 100 / test 99 (seed 20261223 then 20261228, stratified). Fetch ori_pqal.json from https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json

## Measured on 100 val rows

| Variant | Accuracy | Macro recall | yes / no / maybe recall |
|---|---:|---:|---|
| always-yes baseline | 0.56 | 0.333 | 1.000 / 0.000 / 0.000 |
| base, forced label | 0.36 | 0.3571 | 0.2143 / 0.8571 / 0.0000 |
| day 13 prior-corrected | 0.38 | 0.381 | 0.2143 / 0.9286 / 0.0000 |
| day 14 feature classifier | 0.42 | 0.3631 | 0.4643 / 0.5000 / 0.1250 |

Sentence ROUGE-L F1: 0.2358. Chosen confidence threshold tau: 0.3.

## Latency

Mean 0.22 ms/row, p95 0.33 ms/row on 100 val rows.

## Machine

AMD (AuthenticAMD) family 25 (Zen 3), 2 cores @ 3.27 GHz, 8 MB cache, CPU-only, no GPU. Python 3.12.3, numpy only. No GPU run. HF token read-only, no model card upload.

## Verdict

Negative for beating the always-yes baseline on accuracy (0.42 vs 0.56), but maybe recall is no longer collapsed: 0.125 vs 0.0. Macro recall 0.3631 vs baseline 0.333 (small gain) and vs day 13 0.381 (slightly down).

## Files

- eval_day14.py
- eval_day14.json
- README.md

## Run

python t11/day14/eval_day14.py (requires t11/day01/ori_pqal.json)
