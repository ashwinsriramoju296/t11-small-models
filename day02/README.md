# Track 11 Day 2 - real CPU LoRA fine-tune of SmolLM2-135M-Instruct on PubMedQA

Date: 2026-12-22. Host: cloud CPU only, 2 vCPU, 7 GB RAM, no GPU.

## What this is

Day 1 shipped the Unsloth QLoRA notebook for Qwen3-1.7B but could not train (no GPU, BLOCKED-TOOL).
Day 2 does the part a CPU can do for real: it trains a small model end to end on the same PubMedQA
slice and measures it. Every number below comes from `train_lora.py` runs on this host.

Base model: `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0), fp32 on CPU.
Adapter: LoRA r=16, alpha=32, dropout 0.05, on q/k/v/o/gate/up/down projections.
Trainable: 4,884,480 params of 139,399,488 (3.50%).
Objective: causal LM loss on the answer label token only. The prompt asks for one word: yes, no or maybe.
Data: `t11/day01/train.jsonl` (900) and `val.jsonl` (100) from the Day 1 prepare step (PubMedQA, allowed item 16).
Val labels: yes 56, no 30, maybe 14. Majority baseline = 0.56.

Data check (measured): full prompt length mean 372.7 tokens, median 367, p90 504, max 856.
97.9% of prompts are longer than 192 tokens.

## Runs

| run | max_len | lr | steps | train loss first | train loss last | base acc | tuned acc |
|---|---|---|---|---|---|---|---|
| A adapter_lr1e3 | 192 | 1e-3 | 480 (3 chunks) | 25.16 | 1.12 | 0.46 | 0.30 |
| B adapter_lr2e4 | 192 | 2e-4 | 240 | 25.16 | 0.14 | 0.46 | 0.30 |
| C adapter_lr5e5 | 192 | 5e-5 | 120 | 25.16 | 0.11 | 0.46 | 0.50 |
| D adapter_full | 512 | 5e-5 | 120 (2 chunks) | 24.60 | 0.18 | 0.32 | 0.33 |

Run A tuned predictions: 100/100 "no". Run B tuned predictions: 100/100 "no".
Run C tuned: yes 72, no 28; recall yes 0.75, no 0.267, maybe 0.0.
Run D tuned: yes 10, no 90; recall yes 0.107, no 0.90, maybe 0.0.
Per-class recall for A and B: yes 0.0, no 1.0, maybe 0.0.

## Result

No run beats the majority baseline of 0.56. The best tuned run (C) reaches 0.50 and beats the base
model's 0.46, but it does that by swinging the class prior toward "yes", and it scores 0.0 on "maybe".

## Why (measured, not guessed)

1. Overfitting. 4.9M trainable params on 120 to 480 single examples took train loss from 25 to 0.02-0.18
   inside one or two epochs. A 0.02 loss on 120 rows is memorisation, not learning. Steps were cut and lr
   was lowered twice; loss still crashes.
2. The label is the wrong target. Training only the label token teaches the prior of the label, not how to
   read the abstract. The model goes all-in on one class.
3. Context. At max_len 192, 97.9% of prompts are truncated, so the evidence the label depends on is cut.
   At max_len 512 the base model gets worse (0.46 to 0.32), which looks like long-context noise in a 135M
   model: the abstract is there, the model still cannot find the sentence that answers.
4. "maybe" is rare (96 of 900) and never predicted. Unbalanced data plus a one-token objective kills it.

## What the next run must change (Day 3+)

- Train on the full answer text (label plus one citing sentence), so the model learns to read, not to guess a prior.
- Class-balanced sampling (yes/no/maybe equal per batch), and report macro recall, not accuracy.
- Evaluate with early stopping on val loss, and stop before train loss drops under about 0.5.
- Cap context at about 320 tokens and put the question first, right before the answer, instead of at the end of a long abstract.
- A real T4 GPU run of the Day 1 Qwen3-1.7B notebook, which is still the target model. 135M is a smoke target.

## Honest limits

- No GPU on this host, so the target 1.7B model is still untrained (BLOCKED-TOOL, logged Day 1).
- The run is split into chunks of 60 to 180 steps because a single command here stops after 5 minutes. The
  optimizer state resets at each chunk break, which costs a little convergence. Logged in `train_chunk_*.json`.
- 100 val rows: one row is 1 point of accuracy. Differences under about 8 points are not significant.

## Files

- `train_lora.py` - training and eval script (modes smoke / train / eval, flags --lr --max_len --out --resume)
- `bench.py` - step-time probe on this host: 0.8 s at 128 tokens, 1.4 s at 256 tokens
- `train_chunk_*.json` - per-chunk step counts, seconds and the full loss list
- `eval_adapter_*.json` - accuracy, per-class recall, confusion matrix and sample logits
- adapters are local only and are not pushed

## Licence

Base model SmolLM2-135M-Instruct is Apache-2.0 (Hugging Face), notice kept. This code is MIT.
