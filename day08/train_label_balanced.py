"""Track 11 Day 8 - class-balanced, label-only LoRA fine-tune on CPU.

Day 2 trained the label token but on the natural class prior (yes 496 / no 310 /
maybe 94 in train) and the model collapsed to one class. Day 8 keeps the label
objective but changes three things that Day 2's README asked for:

  1. every batch holds exactly one yes, one no and one maybe row (balanced)
  2. prompt capped at 512 tokens, question kept at the end
  3. loss is on the answer label token only (answer-only loss)
  4. validation loss on a balanced val slice after every chunk, used to stop early
  5. report accuracy and per-class recall against always-yes 0.552 / 0.333

Base model: HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0), fp32, CPU.
Data: t11/day01/train.jsonl (900) and val.jsonl (100), PubMedQA item 16.

Training runs in short chunks under the 4 minute command rule. Only the LoRA
adapter carries between chunks (optimizer state resets, documented limit).

Modes:
  python train_label_balanced.py --mode smoke
  python train_label_balanced.py --mode train --start 0  --end 12 --out t11/day08/ckpt_12
  python train_label_balanced.py --mode train --start 12 --end 24 --resume t11/day08/ckpt_12 --out t11/day08/ckpt_24
  python train_label_balanced.py --mode eval --adapter t11/day08/ckpt_24 --tag tuned
  python train_label_balanced.py --mode eval --tag base
"""
import argparse
import json
import os
import random
import shutil
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
TRAIN = "t11/day01/train.jsonl"
VAL = "t11/day01/val.jsonl"
OUT_DIR = "t11/day08"
LABELS = ["yes", "no", "maybe"]
MAX_LEN = 512
SEED = 13
VAL_PER_CLASS = 8  # balanced val slice for the loss check: 24 rows
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SYSTEM = "You answer biomedical questions. Reply with one word: yes, no or maybe."


def load_data(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)["messages"]
            label = msgs[2]["content"].strip().split()[0].lower().strip(".,:")
            if label not in LABELS:
                continue
            rows.append({"user": msgs[1]["content"], "label": label})
    return rows


def build_model(trainable=True):
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if trainable:
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                         target_modules=TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    return model


def label_token_ids(tok):
    ids = {}
    for lab in LABELS:
        enc = tok(" " + lab, add_special_tokens=False).input_ids
        ids[lab] = enc[0]
    return ids


def encode_example(tok, user, label, lab_ids, max_len=MAX_LEN):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, add_special_tokens=False).input_ids
    if len(ids) > max_len:
        ids = ids[-max_len:]  # keep the question at the end
    target = [-100] * len(ids)
    target[-1] = lab_ids[label]  # answer-only loss: the label token only
    return torch.tensor([ids], dtype=torch.long), torch.tensor([target], dtype=torch.long)


def make_batches(rows):
    pools = {lab: [r for r in rows if r["label"] == lab] for lab in LABELS}
    rng = random.Random(SEED)
    for lab in LABELS:
        rng.shuffle(pools[lab])
    n = max(len(v) for v in pools.values())
    batches = []
    for i in range(n):
        batches.append([pools[lab][i % len(pools[lab])] for lab in LABELS])
    return batches


def val_slice(rows):
    out = []
    for lab in LABELS:
        out.extend([r for r in rows if r["label"] == lab][:VAL_PER_CLASS])
    return out


def val_loss(model, tok, lab_ids, rows):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for row in rows:
            ids, target = encode_example(tok, row["user"], row["label"], lab_ids)
            out = model(input_ids=ids, labels=target)
            total += float(out.loss)
            n += 1
    model.train()
    return round(total / n, 4)


def count_metrics(preds, golds, tag):
    n = len(golds)
    acc = sum(p == g for p, g in zip(preds, golds)) / n
    confusion = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(golds, preds):
        confusion[g][p] += 1
    recall = {}
    for g in LABELS:
        tot = sum(confusion[g].values())
        recall[g] = round(confusion[g][g] / tot, 4) if tot else None
    present = [v for v in recall.values() if v is not None]
    gold_counts = {g: sum(confusion[g].values()) for g in LABELS}
    return {
        "tag": tag, "n": n,
        "accuracy": round(acc, 4),
        "macro_recall": round(sum(present) / len(present), 4),
        "per_class_recall": recall,
        "gold_counts": gold_counts,
        "pred_counts": {p: preds.count(p) for p in LABELS},
        "val_always_yes_accuracy": round(max(gold_counts.values()) / n, 4),
        "locked_always_yes_accuracy": 0.552,
        "locked_always_yes_macro_recall": 0.333,
        "confusion": confusion,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default=OUT_DIR + "/adapter_balanced")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tag", default="tuned")
    args = ap.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lab_ids = label_token_ids(tok)
    print("label token ids", lab_ids, flush=True)

    if args.mode in ("smoke", "train"):
        train = load_data(TRAIN)
        val = load_data(VAL)
        batches = make_batches(train)
        if args.mode == "smoke":
            args.start, args.end = 0, 1
            print("smoke: batches", len(batches), "val rows", len(val))
        chunk = batches[args.start:args.end]
        if args.resume and os.path.isdir(args.resume):
            model = PeftModel.from_pretrained(build_model(trainable=False), args.resume, is_trainable=True)
            print("resumed adapter from", args.resume, flush=True)
        else:
            model = build_model()
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr)
        t0 = time.time()
        losses = []
        for i, batch in enumerate(chunk):
            opt.zero_grad()
            batch_loss = 0.0
            ids_len = []
            # backward per example (gradient accumulation over the balanced batch) so only
            # one computation graph is alive at a time; 4 GB RAM host, see README
            for row in batch:
                ids, target = encode_example(tok, row["user"], row["label"], lab_ids)
                ids_len.append(int(ids.shape[1]))
                out = model(input_ids=ids, labels=target)
                loss = out.loss / len(batch)
                loss.backward()
                batch_loss += float(loss)
                del out, loss, ids, target
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(round(batch_loss, 4))
            if i % 2 == 0:
                print("batch {} loss {:.4f} len {} t {:.0f}s".format(
                    args.start + i, losses[-1], ids_len, time.time() - t0), flush=True)
        os.makedirs(args.out, exist_ok=True)
        model.save_pretrained(args.out)
        secs = time.time() - t0
        vl = val_loss(model, tok, lab_ids, val_slice(val))
        prev = []
        vl_path = os.path.join(OUT_DIR, "val_loss.json")
        if os.path.exists(vl_path):
            prev = json.load(open(vl_path))
        best_before = min([p["val_loss"] for p in prev], default=None)
        record = {"start": args.start, "end": args.end, "batches": len(chunk),
                  "examples": len(chunk) * len(LABELS), "lr": args.lr,
                  "max_len": MAX_LEN, "seconds": round(secs, 1),
                  "val_loss": vl, "val_rows": VAL_PER_CLASS * len(LABELS),
                  "first_loss": losses[0] if losses else None,
                  "last_loss": losses[-1] if losses else None,
                  "mean_last4": round(sum(losses[-4:]) / len(losses[-4:]), 4) if losses else None,
                  "early_stop": bool(best_before is not None and vl > best_before),
                  "adapter": args.out, "losses": losses}
        prev.append(record)
        json.dump(prev, open(vl_path, "w"), indent=1)
        print(json.dumps({k: record[k] for k in ("start", "end", "batches", "examples", "seconds",
                                                 "val_loss", "val_rows", "first_loss", "last_loss",
                                                 "mean_last4", "early_stop")}, indent=1))

    elif args.mode == "eval":
        val = load_data(VAL)
        if args.adapter and args.tag != "base":
            model = PeftModel.from_pretrained(build_model(trainable=False), args.adapter)
            note = "balanced label-only LoRA adapter: " + args.adapter
        else:
            model = build_model(trainable=False)
            note = "base model, forced label token"
        model.eval()
        preds, golds, records = [], [], []
        t0 = time.time()
        with torch.no_grad():
            for row in val:
                msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["user"]}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                ids = tok(prompt, add_special_tokens=False, return_tensors="pt",
                          truncation=True, max_length=MAX_LEN).input_ids
                logits = model(input_ids=ids).logits[0, -1]
                scores = {lab: float(logits[lab_ids[lab]]) for lab in LABELS}
                best = max(LABELS, key=lambda k: scores[k])
                preds.append(best)
                golds.append(row["label"])
                records.append({"gold": row["label"], "pred": best,
                                "scores": {k: round(v, 3) for k, v in scores.items()}})
        result = count_metrics(preds, golds, args.tag)
        result["adapter"] = args.adapter or None
        result["max_len"] = MAX_LEN
        result["seconds"] = round(time.time() - t0, 1)
        result["note"] = note
        result["rows"] = records
        out = os.path.join(OUT_DIR, "eval_{}.json".format(args.tag))
        json.dump(result, open(out, "w"), indent=1)
        print(json.dumps({k: result[k] for k in ("tag", "n", "accuracy", "macro_recall",
                                                 "per_class_recall", "gold_counts", "pred_counts",
                                                 "val_always_yes_accuracy",
                                                 "locked_always_yes_accuracy",
                                                 "locked_always_yes_macro_recall",
                                                 "confusion", "seconds")}, indent=1))
        print("wrote", out)


if __name__ == "__main__":
    main()
