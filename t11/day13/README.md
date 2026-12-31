# Track 11 Day 13 - prior (logit) correction on the served path

Date: 2026-12-31. Owner: ashwinsriramoju296. Repo: t11-small-models.

## What this day does

One real CPU experiment. No GPU is used. Qwen3-1.7B on a T4 stays blocked.

The day 12 served path predicts a label from a constrained single-token
argmax over " yes"/" no"/" maybe" on SmolLM2-135M-Instruct (Apache-2.0)
with a 3-example few-shot prompt. "maybe" recall is 0.0 on every path so far.

Day 13 tries a logit adjustment on the three class scores the path already
produces: subtract alpha * log(train prior) from each score, then argmax.
Train priors: yes 0.552, no 0.338, maybe 0.110.

alpha is chosen by 2-fold cross-fitting inside the 900 raw train rows only.
It is never tuned on the 100 val rows. Sweep: 0, 0.25, 0.5, 0.75, 1.0, 1.5.
Chosen alpha: 0.5 (best avg macro recall across the two folds).

## Measured on 100 val rows

| Variant | Accuracy | Macro recall | yes / no / maybe recall |
|---|---:|---:|---|
| always-yes baseline | 0.56 | 0.333 | 1.000 / 0.000 / 0.000 |
| base, forced label | 0.36 | 0.3571 | 0.2143 / 0.8571 / 0.0000 |
| day 12 few-shot path | 0.44 | 0.3571 | 0.5000 / 0.5714 / 0.0000 |
| day 13 prior-corrected | 0.38 | 0.381 | 0.2143 / 0.9286 / 0.0000 |

Sentence ROUGE-L F1 (extractive picker): 0.2378 for all paths.
Valid format: 100 / 100.

Cross-fit fold scores (avg macro recall): alpha 0 -> 0.3344, 0.25 -> 0.3514,
0.5 -> 0.3588, 0.75 -> 0.3566, 1.0 -> 0.3566, 1.5 -> 0.3330.

## Serving speed on this host

CPU: AMD family 23 (Zen 2), 2 cores @ 3.32 GHz, 8 MB cache, CPU-only, no GPU.
Whole served path (sentence picker + label score): mean 1914.38 ms/row,
p95 2131.59 ms/row over the 100 val rows. torch 2.16.0+cpu, python 3.12.3.

## What it means

Prior correction does NOT fix "maybe". "maybe" recall stays 0.0: the three
class scores for "maybe" are always the lowest, and the prior boost is not
enough to make " maybe" the argmax on any val row. The 135M base model does
not separate "maybe" from "no" in its logits.

Macro recall does rise (0.3571 to 0.381) because the adjustment pushes
predictions from "yes" toward "no", matching the train prior better. But
accuracy falls (0.44 to 0.38) and "maybe" is still never predicted. This is
a clear negative result for the stated goal and is reported as-is.

## What to do next

- "maybe" cannot be recovered at 135M on CPU with prior correction alone.
- Need a larger base model (Qwen3-1.7B) on a T4, or a small classifier
  head over embeddings with a held-out split (day 10 style).
- Keep serving the extractive picker (ROUGE-L 0.2378) plus the best label
  decision. The picker side is solid and unchanged.

## Files

- prior_adjust.py
- eval_day13.py
- README.md
- run.log
- eval_day13.json

## Run

Cross-fit + eval:
  python t11/day13/prior_adjust.py
  python t11/day13/eval_day13.py

## Licence

Base model SmolLM2-135M-Instruct, Apache-2.0. Its licence notice is kept.