# Track 11 Day 12 - few-shot label on the served path

Date: 2026-12-30. Owner: ashwinsriramoju296. Repo: t11-small-models.

## What this day does

One real CPU experiment that moves the served path forward. No GPU is used.
Qwen3-1.7B on a T4 stays blocked (no GPU on this host).

Served path (t11/day12/serve.py):
1. Extractive overlap sentence picker over the abstract (day 06 style). The
   sentence is copied verbatim, so grounding is 1.0.
2. Label from a constrained single-token decision on the base model
   (SmolLM2-135M-Instruct, Apache-2.0) with a 3-example few-shot prompt
   (one train example per class). The label is the argmax over the three
   tokens " yes", " no", " maybe", so it cannot drift.

Answer format: `<label> <one verbatim sentence from the abstract>`.

## Measured on 100 val rows (eval_served.py)

| Variant | Accuracy | Macro recall | yes / no / maybe recall |
|---|---:|---:|---|
| always-yes baseline | 0.56 | 0.333 | 1.000 / 0.000 / 0.000 |
| base, forced label | 0.36 | 0.3571 | 0.2143 / 0.8571 / 0.0000 |
| tuned adapter, raw argmax (day 09) | 0.32 | 0.358 | 0.036 / 0.967 / 0.071 |
| new path, few-shot label | 0.44 | 0.3571 | 0.5000 / 0.5714 / 0.0000 |

Sentence ROUGE-L F1 (extractive picker): 0.2378 for all paths.
Valid format: 100 / 100.

## What it means

The few-shot prompt beats the base forced label on accuracy (0.36 to 0.44)
and lifts "yes" recall from 0.21 to 0.50, but it still loses to the
always-yes baseline (0.56). "maybe" recall stays 0.0: the 135M base model
does not predict "maybe" even with examples. This is a real negative result
and is reported as-is. The sentence side is unchanged and solid at 0.2378.

## What to do next

- The label problem is not solved on CPU at 135M. A held-out calibration set
  and a larger base model (Qwen3-1.7B) on a T4 are still needed.
- Keep serving the extractive picker plus the best available label decision.
- Next day: try a small classifier head over embeddings with a held-out split.

## Files

- serve.py
- eval_served.py
- README.md
- run.log
- eval_served.json

## Run

Serve:
  python t11/day12/serve.py --port 8122 --log t11/day12/serve_log.jsonl

Eval:
  python t11/day12/eval_served.py
