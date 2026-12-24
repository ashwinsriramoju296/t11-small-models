# Track 11 Day 3 - full-answer fine-tune, plain words

This is day 3 of the small model work. The goal is a small model that answers
biomedical questions from abstracts and then says why, in one sentence.

## What changed from day 2

Day 2 trained the model to output one word only: yes, no or maybe. It learned
to say the most common word. Day 3 trains on the whole answer, the word plus a
sentence copied from the abstract. The question stays at the end of the input.
Each class gets the same number of training steps. The sequence length is
capped at 320 tokens.

## What is in this folder

| File | What it does |
| --- | --- |
| `prepare_full.py` | builds the data: label + first sentence of the long answer |
| `data_stats.json` | real counts of the data, written by the script |
| `train_full.jsonl` | 1488 class-balanced training examples |
| `val_full.jsonl` | 100 held-out examples, same as day 1 val split |
| `train_sft.py` | the LoRA training script, also does the validation loss check |
| `eval_sft.py` | label recall, macro recall and real generated answers |
| `run.log` | every number, from the real run |
| `eval_base.json`, `eval_tuned.json` | base and tuned results on 100 val rows |
| `eval_loss_*.json` | validation loss at step 300, 450 and 600 |
| `chunk_*.json` | loss per chunk of training |
| `adapter_sft_450/` | the winning adapter (LoRA weights only, about 20 MB) |

## How to run it

```bash
python3 prepare_full.py
python3 train_sft.py --mode train --start 0 --end 150 --lr 2e-4 --out adapter_sft
python3 train_sft.py --mode train --start 150 --end 300 --lr 2e-4 --resume --out adapter_sft
python3 train_sft.py --mode eval-loss --out adapter_sft
python3 eval_sft.py --tag tuned --out adapter_sft
```

There is no GPU on this machine, so training runs in 150 step chunks. The
optimizer state resets at each chunk. Only the adapter weights carry over.
That is a real limit of the run and it is written down in `run.log`.

## Result, in one line

The answer sentence got better. The yes/no/maybe decision did not.

- Validation loss: base 2.988, tuned 2.179 at step 450, 2.185 at step 600.
  The run stopped at step 600 because validation loss went up.
- Label macro recall: base 0.321, tuned 0.333. The always-yes baseline is also
  0.333. Accuracy went from 0.330 to 0.300.
- "maybe" recall is 0.000 in both runs. 94 real training rows are not enough.

## Base model and licence

`HuggingFaceTB/SmolLM2-135M-Instruct`, Apache-2.0. The licence and notice stay
with the weights. The adapter is the same licence.

## Next

1. Measure the sentence, not only the label: ROUGE-L and citation overlap
   against the long answer.
2. Two stage: pick the citing sentence first, then answer from that sentence.
3. Run the same notebook with `Qwen3-1.7B` on a free Colab T4, 4-bit, one epoch,
   and report the same macro recall so the two runs can be compared.
