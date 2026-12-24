"""Track 11 Day 3 - measure the SFT adapter honestly.

Two measurements, both real:
  1. label recall / macro recall by scoring the first answer token (yes/no/maybe)
     at the last prompt position. This is exactly the token the model was
     trained to emit first, so it matches the training objective.
  2. one generated answer per class, greedy, 40 new tokens, so a human can read
     what the model actually writes.

Usage:
  python eval_sft.py --tag base
  python eval_sft.py --tag tuned --out t11/day03/adapter_sft
"""
import argparse
import json
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
LABELS = ["yes", "no", "maybe"]
MAX_LEN = 320


def load_val(limit):
    rows = []
    with open("t11/day03/val_full.jsonl") as handle:
        for line in handle:
            msgs = json.loads(line)
            rows.append({"user": msgs[1]["content"], "answer": msgs[2]["content"].strip()})
    return rows[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default="t11/day03/adapter_sft")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    label_ids = {}
    for lab in LABELS:
        ids = tok(" " + lab, add_special_tokens=False).input_ids
        label_ids[lab] = ids[0]

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if args.tag == "tuned":
        model = PeftModel.from_pretrained(model, args.out)
    model.eval()

    val = load_val(args.limit)
    preds, golds = [], []
    t0 = time.time()
    with torch.no_grad():
        for row in val:
            msgs = [
                {"role": "system", "content": "You answer biomedical questions from the given abstracts."},
                {"role": "user", "content": row["user"]},
            ]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt", truncation=True, max_length=MAX_LEN).input_ids
            logits = model(input_ids=ids).logits[0, -1]
            scores = {lab: float(logits[i]) for lab, i in label_ids.items()}
            preds.append(max(scores, key=scores.get))
            golds.append(row["answer"].split()[0].lower().strip(".,"))

    recall = {}
    for lab in LABELS:
        idx = [i for i, g in enumerate(golds) if g == lab]
        recall[lab] = round(sum(preds[i] == lab for i in idx) / len(idx), 3) if idx else None
    present = [v for v in recall.values() if v is not None]
    acc = round(sum(p == g for p, g in zip(preds, golds)) / len(golds), 3)
    macro = round(sum(present) / len(present), 3)
    confusion = {}
    for g, p in zip(golds, preds):
        confusion.setdefault(g, {}).setdefault(p, 0)
        confusion[g][p] += 1

    # real generations, greedy, one per gold class
    samples = []
    with torch.no_grad():
        for lab in LABELS:
            row = next((r for r in val if r["answer"].split()[0].lower().strip(".,") == lab), None)
            if row is None:
                continue
            msgs = [
                {"role": "system", "content": "You answer biomedical questions from the given abstracts."},
                {"role": "user", "content": row["user"]},
            ]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt", truncation=True, max_length=MAX_LEN).input_ids
            out = model.generate(input_ids=ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
            text = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
            samples.append(
                {
                    "gold": lab,
                    "generated": text,
                    "question_tail": row["user"][-140:],
                }
            )

    results = {
        "tag": args.tag,
        "n": len(golds),
        "accuracy": acc,
        "macro_recall": macro,
        "recall": recall,
        "confusion": confusion,
        "pred_counts": {lab: preds.count(lab) for lab in LABELS},
        "seconds": round(time.time() - t0, 1),
        "max_len": MAX_LEN,
        "samples": samples,
    }
    out_path = "t11/day03/eval_{}.json".format(args.tag)
    json.dump(results, open(out_path, "w"), indent=1)
    print(json.dumps({k: results[k] for k in ("tag", "n", "accuracy", "macro_recall", "recall", "pred_counts", "seconds")}, indent=1))
    for s in samples:
        print("gold {} -> {}".format(s["gold"], s["generated"][:160]))


if __name__ == "__main__":
    main()
