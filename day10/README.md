# Track 11 Day 10 - honest held-out calibration and serving re-check

Date: 2026-12-28. CPU only (fp32). Base model: HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0), LoRA r=16. Dataset: PubMedQA, 900 train / 100 val. Always-yes baseline: accuracy 0.56, macro recall 0.333.

## What I did today

1. Held-out calibration. Day 9 fit its threshold sweep on all 100 val rows, so 0.59 was in-sample. Today I split the same 100 rows into a 50-row calibration fold (A) and a 50-row held-out test fold (B) with a fixed seed (20261228, stratified by label). I fit the threshold sweep on fold A only, then measured raw and calibrated accuracy and macro recall on fold B only. I did not tune on fold B.
2. Serving re-check. I tried Magnitude (CLI installs and runs on CPU). It serves GGUF models, and this track has no GPU-trained GGUF adapter (the 1.7B run is blocked), so the track's served path still runs through the day 8 stdlib shim. I re-ran the shim end to end with 3 real val rows and logged every request and response.

## Results (held-out fold B, 50 rows; gold counts yes 28 / no 15 / maybe 7)

| Variant | Accuracy | Macro recall | Per-class recall (yes / no / maybe) |
|---|---:|---:|---|
| always-yes baseline | 0.56 | 0.333 | 1.000 / 0.000 / 0.000 |
| tuned, raw argmax | 0.32 | 0.345 | 0.036 / 1.000 / 0.000 |
| tuned, calibrated (fit on fold A) | 0.56 | 0.344 | 0.964 / 0.067 / 0.000 |

In-sample on fold A for reference: raw 0.32 / 0.371, calibrated 0.64 / 0.473. Day 9 in-sample on all 100 was 0.59 / 0.402.

## What this means

The 0.59 from day 9 does not replicate on held-out data. Calibrated accuracy on fold B is 0.56, the same as the always-yes baseline, with only a tiny macro-recall gain (0.344 vs 0.333). The threshold sweep was fitting noise on the calibration fold. I report this as a negative result. Raw argmax (0.32) stays far below the baseline. The label problem is still not solved in a robust way.

## Serving

Served by the day 8 stdlib shim (127.0.0.1, OpenAI-style /v1/chat/completions), stdlib only, CPU. Magnitude CLI 0.3.56 installs and runs on this CPU host, but it serves GGUF models and this track has no GPU-trained GGUF adapter, so it cannot serve the track's calibrated decision. 3 real requests, all HTTP 200, logged in serve_log.jsonl.

## Blocked tool

No GPU on this host. Qwen3-1.7B training is blocked and is not run. No 1.7B number and no loss curve are reported. SmolLM2-135M numbers above are the only measured results.

## Files

- calibrate_heldout.py - fixed-seed split, fit on fold A, measure on fold B.
- results_heldout.json - full numbers.
- serve_log.jsonl - 3 real request/response pairs.
- run.log - exact commands and outputs.