# Track 11 Day 11 - served path and one balanced run

Date: 2026-12-29. Owner: ashwinsriramoju296. Repo: t11-small-models.

## What this day does

This day ships a real served path for the PubMedQA small-model work and one
cheap CPU training idea. No GPU is used. Qwen3-1.7B on a T4 stays blocked
(no GPU on this host); the base model is SmolLM2-135M-Instruct (Apache-2.0).

## Served path

`serve.py` is a plain stdlib `http.server` with an OpenAI-style API:

- GET  /v1/models
- POST /v1/chat/completions

Backend, no model and no adapter on the served path:

1. Extractive overlap sentence picker over the abstract (day 06 style). The
   sentence is copied verbatim from the abstract, so grounding is 1.0.
2. Label from the day 09 cue rule (MAYBE_CUES / NO_CUES), otherwise "yes".

Answer format: `<label> <one verbatim sentence from the abstract>`.

## Measured on 100 val rows (eval_served.py)

- Label accuracy: 0.52 (always-yes baseline is 0.56)
- Macro recall: 0.3304
- ROUGE-L F1 of the sentence: 0.2378
- Valid format: 100 / 100

The label is still not learned; the rule over-predicts "yes". This is a real
negative result and is reported as-is. The extractive pick gives a clean
ROUGE-L F1 of 0.2378, matching day 06's overlap-only number.

## Balanced run (train_balanced.py)

One new training idea, cheap on CPU:

- Class-balanced batches (oversample minority classes to 496 each)
- Question placed last
- Early stop on val loss
- 1 epoch, LoRA (r=8) on q_proj/v_proj, lr 2e-4

Result on the 100 val rows (forced-label argmax):

- Forced-label accuracy: 0.29
- Forced-label macro recall: 0.3274
- Val loss (final): 2.2393
- Beats always-yes (0.56)? No.

The label is still not learned. Real negative result, reported as-is.

## Inference engines tried

- Magnitude: installed CLI 0.3.58. BLOCKED-TOOL. SmolLM2 is not in the
  supported family list and the repo has no GGUF files Magnitude can use
  ("This repository has no GGUF files Magnitude can use."). Kept stdlib server.
- Sastra: no installable package; hosted API at api.aisastra.com needs an
  API key and account. BLOCKED-TOOL. Kept stdlib server.

## Files

- serve.py
- eval_served.py
- train_balanced.py
- README.md
- run.log
- eval_served.json
- train_balanced.json

## Run

Serve:
  python t11/day11/serve.py --port 8111 --log t11/day11/serve_log.jsonl

Eval served path:
  python t11/day11/eval_served.py

Balanced run (CPU, ~75 min):
  python t11/day11/train_balanced.py
