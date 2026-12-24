# Track 11 Day 4 - does the tuned model write better sentences? (plain words)

Day 2 and Day 3 showed the yes / no / maybe answer does not get better. Day 3 also
showed the model learned to write a sentence. This day puts a number on that
sentence, so it is not just my opinion from three samples.

## The question for this day

The model is asked: read these abstracts, answer yes / no / maybe, then give one
sentence from the abstracts that supports the answer. How close is that sentence
to the sentence the real PubMedQA answer uses?

## How it is measured

I generate the answer for the same 100 held out rows with the base model and with
the Day 3 adapter, greedy decoding, 64 new tokens. Then I compare the sentence
against the gold sentence (the first sentence of the long answer) with three
numbers:

- `rouge_l_f`: overlap of the longest common word sequence, F1. Higher is better.
- `ground_precision`: how much of the generated sentence uses words from the
  abstract. Low means it invents.
- `gold_cover`: how much of the gold sentence the generated sentence covers.

## Result

| number | base | tuned | change |
| --- | --- | --- | --- |
| rouge_l_f | 0.1068 | 0.1836 | +72 pct |
| ground_precision | 0.4625 | 0.5426 | +0.080 |
| gold_cover | 0.1104 | 0.1924 | +0.082 |
| rows with no sentence at all | 21 of 100 | 2 of 100 | better |

So the sentence claim is real. The adapter writes something in 98 rows out of 100
instead of 79, and it is closer to the gold sentence in almost every measure.

## What got worse

The label format broke. In free generation only 30 of 100 tuned rows start with a
label word, and all 30 of those say "maybe". The rest run straight into abstract
text. The base model starts with a label in 28 rows. Day 3 training taught the
model to copy abstract sentences and it lost the habit of answering first.

Also, half of what the tuned model writes is not in the abstract
(`ground_precision` 0.54), and it covers only about a fifth of the gold sentence
(`gold_cover` 0.19). The sentences are still abstract fragments, not clean claims.

## Files

| file | what it is |
| --- | --- |
| `eval_rouge.py` | the whole measurement; `--start/--end` writes a shard, `--summarize` adds it up |
| `gen_*.jsonl` | one line per row: gold sentence, generated sentence, all numbers |
| `rouge_base.json`, `rouge_tuned.json` | the summary and 8 readable samples per model |
| `run.log` | every number and every command with its run time |

## How to run it

```bash
python3 t11/day04/eval_rouge.py --tag base  --start 0  --end 50
python3 t11/day04/eval_rouge.py --tag base  --start 50 --end 100
python3 t11/day04/eval_rouge.py --tag tuned --start 0  --end 50
python3 t11/day04/eval_rouge.py --tag tuned --start 50 --end 100
python3 t11/day04/eval_rouge.py --tag base  --summarize
python3 t11/day04/eval_rouge.py --tag tuned --summarize
```

It needs the Day 3 files `val_full.jsonl` and `adapter_sft/`, so run Day 3 first.

## Honest limits

- No GPU on this machine. All numbers come from the CPU run of a 135M model.
  A 1.7B model on a free Colab T4 is still blocked, and no T4 numbers are written.
- 100 val rows. A one point change is noise; the 8 point ROUGE-L gap is not.
- The label accuracy is not reported here, because 70 rows never answer the label
  question. The label task was measured properly on Day 3.

## Next

1. Pick the citing sentence first with plain search over the abstract, no model.
2. Force the first token to be yes, no or maybe, then measure ROUGE-L again only on
   rows that pass the format check.
3. Same notebook, Qwen3-1.7B, 4 bit, one epoch, on a T4 when one exists.
