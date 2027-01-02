# Track 11 Day 15 - evaluation harness (catch-up run)

Date: 2027-01-01. Owner: Ashwin Sriramoju. Repo: t11-small-models.
This is the day 15 catch-up run (the original day 15 was lost to a rate limit).

## What this day builds

1. `eval_harness.py` - one evaluation harness with one interface.
2. `leakage_audit.py` - duplicate / near-duplicate / split-overlap audit.
3. `threshold_sweep.py` - full threshold sweep for the "maybe" band on the cal fold.
4. JSON outputs for all three runs, the audit and the sweep.
5. `run.log` and this README.

## Harness interface

```
python eval_harness.py INPUT.json [--out OUT.json]
```

Input JSON:

```json
{
  "run": "day14",
  "split": "val",
  "labels": ["yes", "no", "maybe"],
  "gold": ["no", "yes", ...],
  "pred": ["no", "yes", ...],
  "latency_ms": [0.21, 0.33, ...]
}
```

`latency_ms` is optional; if absent, latency is taken from `latency_summary` if present.
The harness computes: accuracy, balanced accuracy, per-class precision and recall,
macro recall, macro precision, confusion matrix (rows = gold, cols = pred),
always-yes base rate, and latency mean and p95. One script, one interface, used
to re-score day 13, day 14 and day 16.

## Leakage audit findings

Dataset: PubMedQA `ori_pqal.json`, 1000 records, MIT licence,
source https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json.
Split reproduced from the day 14 / day 16 code (random.Random(20261223) then
random.Random(20261228) stratified): train 702, cal 99, test 99, val 100.

- Distinct questions: 1000. Exact duplicate questions: 0 (0 extra rows).
- Near-duplicate pairs (seqmatcher >= 0.9): 0. Token-jaccard >= 0.9: 0.
- Split overlap (exact question): 0 for every pair (train/cal/test/val).
- Near-overlap between splits: 0 for every pair.
- Label distribution: train yes 386 / no 242 / maybe 74; cal 55/34/10;
  test 55/34/10; val 56/28/16.

Conclusion: no leakage found. The earlier scores are not inflated by duplicate or
overlapping questions. Any overfitting must come from model capacity, not data
leakage.

## Three-run comparison (val split, 100 rows, re-scored through the harness)

| Run | Accuracy | Balanced acc | Macro recall | yes recall | no recall | maybe recall | Latency mean (ms) | Latency p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| day 13 prior-corrected | 0.38 | 0.381 | 0.381 | 0.2143 | 0.9286 | 0.0 | 1914.38 | 2131.59 |
| day 14 TF-IDF + LR band | 0.42 | 0.3631 | 0.3631 | 0.4643 | 0.5 | 0.125 | 0.22 | 0.33 |
| day 16 neural (1.04M params) | 0.41 | 0.3542 | 0.3542 | 0.4286 | 0.5714 | 0.0625 | 0.08 | 0.11 |

Always-yes base rate on val: 0.56.

Day 13 latency is the saved served-path aggregate (sentence picker + label),
not a per-row harness measurement. Day 14 and day 16 latency measured by the
harness on val.

## Threshold sweep (maybe band, calibration fold only)

Full sweep of tau in [0.00, 1.00] (step 0.01) on the 99-row cal fold for the
day 14 model. Macro recall peaks at tau = 0.34 (cal macro 0.4793, maybe recall
0.3, accuracy 0.5253). tau 0.00 gives 0.452 (maybe 0.2); tau 0.35 drops to
0.3683. On test, tau 0.34 gives macro recall 0.4774 and maybe recall 0.5.

Recommended threshold: 0.34 (cal-macro maximum, and the first value that lifts
maybe recall above the 0.2 plateau). The day 16 model sweep peaks at tau 0.73
(cal macro 0.3799, maybe 0.3).

## Recommendation

- No data leakage, so the negative results stand.
- The harness now gives one consistent comparison; day 13 has the best macro
  recall (0.381) but the worst latency (1914 ms) and zero maybe recall.
- Day 16 is fastest (0.08 ms) but lowest macro recall (0.3542).
- Next try: a larger base model (Qwen3-1.7B) on a GPU, or a small classifier
  head over embeddings with a larger calibration fold, so the maybe band can
  be tuned with more than 99 rows. The 1.7B Unsloth fine-tune stays blocked
  (no GPU, no Hugging Face write token, no Unsloth install) - logged once.

## Licence

Base model SmolLM2-135M-Instruct, Apache-2.0 (day 13). Dataset PubMedQA MIT.