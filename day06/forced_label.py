"""Track 11 Day 6, part 2 - force the label token.

Day 2 and Day 3 both failed at the label: the tuned 135M model answers "maybe"
for every row, or drops the label format and writes abstract text. Free
generation gives the label question to a model that was trained on long
answers, so the first token is a lottery.

Here the label is not generated. It is scored. One forward pass per row, then
the argmax over exactly three token ids: " yes", " no", " maybe". That is
constrained classification, not generation, so it cannot drift.

Runs on the same 100 validation rows as Day 4, twice: base model, and the Day 3
SFT adapter at step 450. Reports accuracy, macro recall, per-class recall and
the confusion matrix, against the always-yes majority baseline.

Usage:
  python t11/day06/forced_label.py --only base
  python t11/day06/forced_label.py --only tuned
"""
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
ADAPTER = "t11/day03/adapter_sft_450"
VAL = "t11/day03/val_full.jsonl"
OUT = "t11/day06/forced_label.json"
MAX_LEN = 320
SYSTEM = (
    "You answer biomedical questions from the given abstracts. "
    "Use only the abstracts. Answer with one word first: yes, no or maybe. "
    "Then give one sentence that cites the abstract."
)
LABELS = ["yes", "no", "maybe"]


def load_val():
    rows = []
    with open(VAL) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)
            rows.append({"user": msgs[1]["content"],
                         "gold_label": msgs[2]["content"].split()[0].lower().strip(".,:")})
    return rows


def label_ids(tok):
    ids = []
    for word in LABELS:
        enc = tok.encode(" " + word, add_special_tokens=False)
        ids.append(enc[0])
    return ids


def run(tag, adapter=None):
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    lid = label_ids(tok)
    rows = load_val()
    preds = []
    with torch.no_grad():
        for row in rows:
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": row["user"]}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt",
                      truncation=True, max_length=MAX_LEN).input_ids
            logits = model(input_ids=ids).logits[0, -1]
            scores = [float(logits[i]) for i in lid]
            best = max(range(3), key=lambda k: scores[k])
            preds.append({"gold": row["gold_label"], "pred": LABELS[best],
                          "scores": {LABELS[k]: round(scores[k], 3) for k in range(3)}})
    n = len(preds)
    correct = sum(1 for p in preds if p["gold"] == p["pred"])
    confusion = {g: {q: 0 for q in LABELS} for g in LABELS}
    for p in preds:
        confusion[p["gold"]][p["pred"]] += 1
    recall = {}
    for g in LABELS:
        total = sum(confusion[g].values())
        recall[g] = round(confusion[g][g] / total, 4) if total else None
    present = [r for r in recall.values() if r is not None]
    gold_counts = {g: sum(confusion[g].values()) for g in LABELS}
    majority = round(max(gold_counts.values()) / n, 4)
    result = {"tag": tag, "adapter": adapter, "n": n,
              "accuracy": round(correct / n, 4),
              "macro_recall": round(sum(present) / len(present), 4),
              "per_class_recall": recall,
              "gold_counts": gold_counts,
              "always_yes_baseline": majority,
              "confusion": confusion,
              "preds": preds,
              "samples": preds[:10]}
    print(json.dumps({k: result[k] for k in ("tag", "accuracy", "macro_recall",
                                            "per_class_recall", "gold_counts",
                                            "always_yes_baseline", "confusion")}, indent=1))
    return result


def main():
    import os
    import sys
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    data = {}
    if only and os.path.exists(OUT):
        data = json.load(open(OUT))
    if only != "tuned":
        data["base"] = run("base")
    if only != "base":
        data["tuned"] = run("tuned", ADAPTER)
    json.dump(data, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
