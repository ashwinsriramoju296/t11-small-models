# Track 11 Day 8 - label decision and serving check (2026-12-26)

Day 2, 3, 4 and 6 showed the same gap: the sentence half of the task works, the
yes / no / maybe label decision does not. Day 8 tests the one label-only recipe
that earlier days asked for (class-balanced batches, 512 token cap, answer-only
loss, early stop on val loss), tests a two-stage path, and runs a real CPU
serving check over an OpenAI-style local HTTP endpoint.

All numbers below come from real CPU runs on this host on 2026-12-26. No GPU.
Nothing is estimated and no 1.7B number is written.

Base model: `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0), fp32, CPU.
Adapter: LoRA r=16 alpha=32 on 7 linear layers, 4,884,480 trainable params.
Data: PubMedQA item 16, 1000 records, train 900 / val 100. Val labels: yes 56 /
no 30 / maybe 14. Locked always-yes baseline on the full 1000 rows: accuracy
0.552 / macro recall 0.333. On this 100-row val split always-yes is 0.56
accuracy / 0.333 macro recall.

## 1. Class-balanced label-only fine-tune

`train_label_balanced.py`: each batch holds exactly one yes, one no and one maybe
row (3 examples, gradient accumulation with one backward per example to fit the
4 GB RAM host). Prompt capped at 512 tokens with the question kept last. Loss is
on the answer label token only. Val loss on a balanced 24-row slice (8 per
class) after every 8-batch chunk. LR 2e-4, AdamW.

Val loss per chunk (real):

| batches | examples | val loss | train last | early stop |
|---|---|---|---|---|
| 0-8 | 24 | 5.7805 | 7.1462 | no |
| 8-16 | 24 | 1.4101 | 1.4145 | no |
| 16-24 | 24 | 1.2138 | 1.1626 | no |
| 24-32 | 24 | 1.1883 | 1.3509 | no (best, `ckpt_32`) |
| 32-40 | 24 | 1.2144 | 1.0460 | yes (stopped) |

Best checkpoint: `ckpt_32` (40 batches, 120 examples, 20 per class). Val loss
fell from 5.78 to 1.19 and then stopped improving. The early-stop rule fired at
chunk 40.

### Label result, 100 val rows (forced argmax over the 3 label tokens)

| model | accuracy | macro recall | yes | no | maybe |
|---|---|---|---|---|---|
| always yes (val split) | 0.56 | 0.333 | 1.000 | 0.000 | 0.000 |
| base model, cap 512 | 0.30 | 0.328 | 0.018 | 0.967 | 0.000 |
| day 8 balanced tuned | 0.30 | 0.333 | 0.000 | 1.000 | 0.000 |
| locked always-yes (full 1000) | 0.552 | 0.333 | - | - | - |

The tuned model predicts "no" for all 100 rows. Val loss went down, but the
label decision did not get better: accuracy 0.30 is below the always-yes 0.56,
and macro recall 0.333 equals the always-yes macro recall. Balancing the batch
moved the collapse from "yes" (Day 2) to "no"; it did not teach the label.
This is a clean negative result.

## 2. Two-stage path: picker first, then the label

`two_stage.py` does stage 1 with the Day 6 overlap picker (no model, clean tie
break, no gold answer) and stage 2 with three label options on the same 100 val
rows:

- tuned only: argmax of the Day 8 balanced adapter logits
- rule only: a cue rule over the picked sentence (maybe cues, then negation
  cues, else yes)
- rule + tuned: the rule adds +8.0 to its label logit, then argmax

| method | accuracy | macro recall | yes | no | maybe |
|---|---|---|---|---|---|
| tuned only | 0.30 | 0.333 | 0.000 | 1.000 | 0.000 |
| rule only | 0.53 | 0.351 | 0.911 | 0.000 | 0.143 |
| rule + tuned (+8.0) | 0.53 | 0.351 | 0.911 | 0.000 | 0.143 |

Stage 1 sentence quality: overlap picker ROUGE-L F1 0.211 on this day 1 val
split (Day 6 got 0.2378 on the day 3 val split; different split, same scorer),
grounded 100 / 100 because the sentence is copied from the abstract.

The combination equals the rule alone. The model logits (about 26-30) are
swamped by the +8.0 rule bonus and the rule itself is the better labeler at
this scale. A bonus sweep is in `results.json`; it is tuned on val, so treat
it as reference only. The boost is accuracy 0.53 against always-yes 0.56 and
macro recall 0.351 against 0.333. The label is still not learned.

## 3. Serving check (no GPU)

`serve_shim.py` is a stdlib `http.server` shim on 127.0.0.1. It answers
`GET /v1/models` and `POST /v1/chat/completions` in the OpenAI chat shape, using
the Day 8 adapter (`ckpt_32` copied to `ckpt_best`) plus the overlap picker and
the cue rule. Every request and response pair is written to `serve_log.jsonl`.

Real run: 3 validation rows sent, all HTTP 200, ~1.8-2.7 s per request on CPU:

| gold | answer (first 80 chars) | label match |
|---|---|---|
| yes | yes Patients usually complain about numbness in the nasal tip after microfat injections. | true |
| no | yes The purpose of this survey was to ascertain the most common surgical... | false |
| no | yes Anastomotic leakage is the most threatening early complication... | false |

The endpoint works and returns grounded answers. The rule-driven label is still
the weak part (1 of 3 on these rows), which matches the 0.53 val accuracy.

## 4. Which tool would serve this in production, Magnitude or Sastra?

Checked on 2026-12-26:

- **Magnitude** (`github.com/magnitudedev/magnitude`): real open-source inference
  engine. Root `LICENSE` is Apache-2.0. Runs on Apple Silicon, NVIDIA, AMD, Intel
  and CPU only. It exposes an OpenAI-compatible API at
  `http://127.0.0.1:10100/inference/v1` and an Anthropic-compatible one. Caveat
  found in issue #270 (25 Nov 2026): the Rust `inference/` workspace declares
  `license = "UNLICENSED"` while the root licence is Apache-2.0; a maintainer
  commented that the root Apache-2.0 covers all of their code. Metadata is
  inconsistent, so check that before shipping.
- **Sastra** (`aisastra.com`): a managed cloud API and GPU rental console. No
  public source repo and no open licence were found. Its API is
  `https://api.aisastra.com/v1/chat/completions` with its own model ids
  (`sastra-v1`, `sastra-v1-turbo`), paid monthly plans (Hobby $0, Pro $29,
  Enterprise custom) plus per-token pricing. It serves its own hosted models and
  does not show a path to load our local LoRA adapter without renting a GPU and
  using its own console.

**Choice: Magnitude** for production serving of this small tuned model. It is
open source (Apache-2.0 at root, with the documented Cargo metadata caveat), it
runs on CPU, and it already speaks the OpenAI chat completions shape that the
agents of the other tracks use. Sastra is a hosted paid service with no public
repo or licence, and it serves its own models, so it is not the fit for a local
135M model plus LoRA adapter.

## Blockers

- **BLOCKED-TOOL: GPU.** No GPU on this host (2 vCPU, 4 GB RAM, CPU only). The
  Qwen3-1.7B / T4 run is still blocked. No 1.7B number is written on Day 8.
- The 4 GB RAM host killed the first smoke run (exit 137, OOM) when three
  512-token examples were kept in one graph. Fixed by one backward per example
  inside the balanced batch. Noted here so the limit is visible.
- Adapters are local only (`ckpt_32` is 19 MB) and are not pushed, same as Day 2.
  The trained adapter can be rebuilt from the commands below.

## Files

| file | what it is |
|---|---|
| `train_label_balanced.py` | class-balanced label-only LoRA train and eval (modes smoke/train/eval, chunk flags, resume, early stop on val loss) |
| `two_stage.py` | picker sentence first, then rule / tuned / rule+tuned label (reads `eval_tuned.json` rows) |
| `serve_shim.py` | stdlib HTTP OpenAI-style shim, `--client` sends real val rows |
| `eval_day08.py` | collects all JSON into `results.json` and prints the tables |
| `run.log` | raw command output from the real runs |
| `results.json` | every measured number, per-chunk losses, two-stage summary, serving pairs |
| `README.md` | this file |

Local evidence files not pushed (regenerable): `eval_base.json`,
`eval_tuned.json`, `val_loss.json`, `two_stage.json`, `serve_log.jsonl`,
`serve_server.log`, adapter `ckpt_32`. `results.json` holds their summaries and
the 3 serving request/response pairs.

## Reproduce

```bash
cd t11  # repo root with day01 data built from PubMedQA ori_pqal.json
python3 day01/prepare_data.py
python3 day08/train_label_balanced.py --mode train --start 0  --end 8  --lr 2e-4 --out t11/day08/ckpt_8
python3 day08/train_label_balanced.py --mode train --start 8  --end 16 --lr 2e-4 --resume t11/day08/ckpt_8  --out t11/day08/ckpt_16
python3 day08/train_label_balanced.py --mode train --start 16 --end 24 --lr 2e-4 --resume t11/day08/ckpt_16 --out t11/day08/ckpt_24
python3 day08/train_label_balanced.py --mode train --start 24 --end 32 --lr 2e-4 --resume t11/day08/ckpt_24 --out t11/day08/ckpt_32
python3 day08/train_label_balanced.py --mode train --start 32 --end 40 --lr 2e-4 --resume t11/day08/ckpt_32 --out t11/day08/ckpt_40  # early stop
python3 day08/train_label_balanced.py --mode eval --adapter t11/day08/ckpt_32 --tag tuned
python3 day08/train_label_balanced.py --mode eval --tag base
python3 day08/two_stage.py
python3 day08/serve_shim.py --port 8098 --adapter t11/day08/ckpt_32 --log t11/day08/serve_log.jsonl &
python3 day08/serve_shim.py --client --port 8098 --n 3
python3 day08/eval_day08.py
```

## Commit SHAs for day08/

- `2bfa183ee7d508f09867c3c355359ea75cc73a66` - day08/serve_shim.py
- `cf8b1d45577a460977bfca19d5405b975a027458` - day08/train_label_balanced.py, day08/eval_day08.py
- `51ebf8944e8239e5274c109965bd3e98f9a9d767` - day08/two_stage.py
- `69e220e47b4ddb8ba753adbe3082bcde7b13ff83` - day08/run.log, day08/results.json
- this README is in the commit directly after `69e220e47b4ddb8ba753adbe3082bcde7b13ff83`

## Licence

Base model `HuggingFaceTB/SmolLM2-135M-Instruct` is Apache-2.0; the notice stays
with the weights and the adapter. This code is MIT. Dataset: PubMedQA
(github.com/pubmedqa/pubmedqa), allowed item 16.
