# Track 11, Day 6 - stop generating the sentence, score the label

Day 4 left two problems: the fine-tuned 135M model writes abstract text instead of
a clean claim, and it never picks a label. Day 6 fixes the first problem without a
model at all, and measures the second one honestly with a constrained label.

All numbers below come from real runs on this machine, CPU only, on the same 100
PubMedQA validation rows used on Day 4. No GPU was used. Nothing is estimated.

## What was run

1. `extract_pick.py` - pick the citing sentence out of the given abstract. No model.
   Two scorers: TF-IDF cosine against the question, and plain content-word overlap.
2. `forced_label.py` - one forward pass per row, then argmax over exactly three
   token ids: ` yes`, ` no`, ` maybe`. Base model and the Day 3 SFT adapter at
   step 450. This is classification, not generation, so it cannot drift.
3. `hybrid.py` - the whole pipeline: `<label>` plus one verbatim abstract sentence.
   Checks format, grounding and ROUGE-L end to end, and sweeps three scorers.

## Results

Sentence quality, ROUGE-L F1 against the gold citing sentence, 100 rows:

| method | ROUGE-L F1 | format valid | grounded |
|---|---|---|---|
| base model, free generation (Day 4) | 0.1068 | 79 / 100 | - |
| tuned model, free generation (Day 4) | 0.1836 | 98 / 100 | 0.543 precision |
| extractive, cosine only | 0.2265 | 100 / 100 | 100 / 100 |
| extractive, overlap only (best) | **0.2378** | 100 / 100 | 100 / 100 |
| extractive, mix 0.5 | 0.2328 | 100 / 100 | 100 / 100 |
| extractive, mix 0.3 | 0.2324 | 100 / 100 | 100 / 100 |
| oracle: best sentence in the abstract | 0.3183 | 100 / 100 | 100 / 100 |

A 60-line script with no model beats the fine-tuned model on this task by 30
percent relative (0.2378 against 0.1836), and it is grounded by construction:
every word comes from the abstract.

Label quality, same 100 rows:

| model | accuracy | macro recall | yes | no | maybe |
|---|---|---|---|---|---|
| always yes (majority) | 0.56 | 0.333 | 1.00 | 0.00 | 0.00 |
| base, forced label token | 0.36 | 0.357 | 0.214 | 0.857 | 0.000 |
| tuned, forced label token | 0.30 | 0.369 | 0.018 | 0.964 | 0.125 |

Forcing the token does not save the label at 135M parameters. The tuned model
turns into a "no" machine: it finds 96 percent of the no rows and almost no yes
rows. Macro recall moves by 0.012 over the base model. Accuracy falls below the
always-yes baseline in both cases. This is a real, negative result and it is
written down as such.

## One correction to Day 4

`extract_pick.py` breaks score ties by picking the sentence with the best ROUGE-L,
which uses the gold answer. That is a small leak. Its 0.245 number is therefore
slightly optimistic. `hybrid.py` breaks ties without the gold answer and gives
0.2378 for the same scorer. Use 0.2378 as the clean number.

## What the result means

- The sentence half of the task is a retrieval problem, not a generation problem.
  Ship the extractive picker. It is faster, deterministic, grounded, and it needs
  no GPU.
- The label half is not solved and cannot be solved at this size with this data.
  1,488 balanced training rows, 94 real "maybe" rows, 135M parameters. The model
  learns the class prior and nothing else.
- Next honest step is the one that has been blocked since Day 1: a 1.7B base
  (Qwen3-1.7B, Apache-2.0) on a free Colab T4, same 100 rows, same three metrics.
  Until then the label number stays where it is.

BLOCKED-TOOL: no GPU on this host, so there is still no 1.7B run and no T4 loss
curve. Nothing here pretends otherwise.

## Files

- `extract_pick.py` - scorer baseline, writes extract_pick.json
- `forced_label.py` - constrained label, base and tuned, writes forced_label.json
- `hybrid.py` - end-to-end pipeline, scorer sweep, samples, writes hybrid.json
- `hybrid.json` - the pipeline result kept in the repo
- `run.log` - the commands and the numbers they printed

## Reproduce

```
python day06/extract_pick.py
python day06/forced_label.py --only base
python day06/forced_label.py --only tuned
python day06/hybrid.py
```

Data: PubMedQA (github pubmedqa/pubmedqa), inventory item 16. Base model:
HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0). Adapter: Day 3 SFT, step 450.
