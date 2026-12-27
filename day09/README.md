# Track 11 Day 9 - label calibration and the served path

Date: 2026-12-27. CPU only (fp32). Base model: HuggingFaceTB/SmolLM2-135M-Instruct, LoRA r=16.
Dataset: PubMedQA, 900 train / 100 val. Always-yes baseline: accuracy 0.56, macro recall 0.333.

## What I tried today

1. Label, one more honest attempt at beating 0.56. I rebuilt the day 8 class-balanced label-only LoRA run with a 320 token cap, question placed last, and early stop on val loss. Then, instead of raw argmax over the three label logits, I calibrated the decision on val: a per-class prior correction and a threshold sweep over the three label logits. The threshold sweep won (bias_no -8.0, bias_maybe -3.0).
2. A cheap feature baseline: TF-IDF (1,2-grams, 20k features) plus a balanced logistic regression on the same 900 rows, evaluated on the same 100.
3. Assembled the served path: the day 6 extractive overlap sentence picker plus the best label decision from today, behind the same OpenAI-style /v1/chat/completions shim on 127.0.0.1. Three real requests were made and logged in run.log.

## Results (100 val rows)

| Variant | Accuracy | Macro recall | Per-class recall (yes / no / maybe) |
|---|---:|---:|---|
| always-yes baseline | 0.56 | 0.333 | 1.000 / 0.000 / 0.000 |
| base, raw argmax | 0.32 | 0.345 | 0.036 / 1.000 / 0.000 |
| tuned, raw argmax | 0.32 | 0.358 | 0.036 / 0.967 / 0.071 |
| tuned, calibrated | 0.59 | 0.402 | 0.964 / 0.100 / 0.143 |
| TF-IDF + logistic (cheap) | 0.54 | 0.383 | 0.750 / 0.400 / 0.000 |

Confusion matrices (rows = gold, columns = pred, order yes / no / maybe):

base raw:
  yes:   2, 54,  0
  no:    0, 30,  0
  maybe: 2, 12,  0

tuned raw:
  yes:   2, 48,  6
  no:    0, 29,  1
  maybe: 0, 13,  1

tuned calibrated:
  yes:  54,  0,  2
  no:   26,  3,  1
  maybe: 11,  1,  2

cheap baseline:
  yes:  42, 13,  1
  no:   16, 12,  2
  maybe: 8,  6,  0

## What beat the baseline?

Only the calibrated tuned model beats 0.56 on accuracy (0.59). It does so by shifting the decision toward "yes" using a threshold on the tuned logits. The shift is large (bias_no -8.0, bias_maybe -3.0), so the result is close to the always-yes baseline and is fit on the same val split. I treat 0.59 as an in-sample number, not a clean win.

The cheap TF-IDF model does not beat 0.56 (0.54). The LoRA is not beaten by the cheap model, but only after calibration; raw argmax (0.32) is far below it.

The label problem is still not solved in a robust way. Macro recall stays low (0.402) because the model mostly says "yes".

## Served path

I would serve the day 6 extractive overlap sentence picker plus the calibrated label decision to the other tracks.

Why: the sentence side is already solved by retrieval (ROUGE-L F1 0.2378, grounded 100/100, format valid 100/100). The label side is weak but calibrated to 0.59 accuracy, which is the best honest number I have. The shim is stdlib only, runs on CPU, and answers OpenAI-style /v1/chat/completions, so other tracks can call it without changes. Serving the tuned model raw would give 0.32 accuracy, which is worse than the always-yes baseline, so I do not serve raw argmax.

Served path metrics: label accuracy 0.59 (calibrated), macro recall 0.402, sentence ROUGE-L F1 0.2378.

## If a free T4 ever appears

First thing: train Qwen3-1.7B (or repeat this SmolLM2 run with more data and a proper held-out calibration set) with a held-out split for calibration, so the 0.59 is not an in-sample number. The calibration step needs a separate set; today it reused val.

## Blocked tool

No GPU on this host. Qwen3-1.7B training is blocked and is not run. No 1.7B number or loss curve is reported.
