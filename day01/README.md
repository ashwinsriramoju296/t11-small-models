# Track 11 - small model fine-tuning (about 1.7B)

Day 1: 2026-12-21. Goal: tune one small model on my own datasets so it can power the writing and agent work in the other tracks, then serve it to them.

## What is in this repo today

- `day01/prepare_data.py` - builds the training data from PubMedQA. Runs on CPU.
- `day01/t11_qlora_pubmedqa.ipynb` - the Unsloth QLoRA notebook. Runs on a free Colab T4.
- `day01/run.log` - the real output of the data script.

## Base model

`unsloth/Qwen3-1.7B-unsloth-bnb-4bit`, Apache-2.0 licence, 4-bit load, LoRA r=16 on the attention and MLP projections. It fits a free T4 with 2,048 token sequences.

## Dataset

PubMedQA, `github.com/pubmedqa/pubmedqa`, file `data/ori_pqal.json`. This is on the allowed dataset list (item 16, Medical Q&A PubMedQA). 1,000 biomedical questions, each with abstracts, a long answer and a yes/no/maybe label.

Real numbers from the run I did:

```
records in source: 1000
examples kept: 1000
train: 900 val: 100
mean user characters: 1466.5
label counts: {"maybe": 110, "no": 338, "yes": 552}
```

The split is fixed at seed 20261221. The label mix is unbalanced, so the first useful metric is per-class recall, not plain accuracy: a model that always says "yes" already scores 55.2 pct.

## How to run

1. Open `day01/t11_qlora_pubmedqa.ipynb` in Google Colab, pick a T4 GPU.
2. Run the install cell, then upload `train.jsonl` and `val.jsonl` (make them with `python3 prepare_data.py` next to `ori_pqal.json`).
3. Run the training cell. It prints the loss every 10 steps. Keep that log.
4. Run the sample cell and paste the real outputs into the run log.

## Training status on 2026-12-21

BLOCKED-TOOL: no GPU on this machine. The notebook is written and the data is real, but no training run has happened yet, so there is no loss curve in this repo today. I will not write a made-up one.

The T4 run takes about 25 to 40 minutes for one epoch on 900 examples. When it runs, the log goes in `day01/train.log` and the adapter goes to `day01/qwen3-1.7b-pubmedqa-lora/`.

## Serving plan

The adapter sits on the 4-bit base. Two routes:
1. Merge to 16-bit, convert to GGUF, serve as a local OpenAI-style endpoint.
2. Serve the LoRA directly.

Day 2 measures both on the same prompts and picks the faster one for the agent work.

## Licence

Code here is MIT. The base model stays Apache-2.0 with its notice. PubMedQA data keeps its own terms, cited above.
