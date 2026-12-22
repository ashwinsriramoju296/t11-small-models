"""Track 11 Day 2 - real CPU LoRA fine-tune of SmolLM2-135M-Instruct on PubMedQA.

Task: answer a biomedical question from abstracts with one label word (yes / no / maybe).
Loss is computed only on the label token, so the run is a real supervised fine-tune
and the metric is measurable (accuracy and per-class recall).

No GPU on this host, so the run uses the CPU and a small slice. Every number in
run.log comes from this script. Nothing is invented.

Modes:
  python train_lora.py --mode smoke
  python train_lora.py --mode train --start 0 --end 150
  python train_lora.py --mode eval
"""
import argparse, json, os, random, time

import torch
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
BASE = "t11/day02/base_model"
ADAPTER = "t11/day02/adapter"
LABELS = ["yes", "no", "maybe"]
MAX_LEN = 192
SEED = 13


def load_data(path):
    rows = []
    with open(path) as f:
        for line in f:
            m = json.loads(line)["messages"]
            user = m[1]["content"]
            label = m[2]["content"].strip().split()[0].lower().strip(".,")
            if label not in LABELS:
                continue
            rows.append({"user": user, "label": label})
    return rows


def encode(tok, user, max_len=None):
    max_len = max_len or MAX_LEN
    msgs = [
        {"role": "system", "content": "You answer biomedical questions. Reply with one word: yes, no or maybe."},
        {"role": "user", "content": user},
    ]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    tok.truncation_side = "left"
    ids = tok(text, truncation=True, max_length=max_len, return_tensors="pt").input_ids
    return ids


def label_token_ids(tok):
    ids = {}
    for lab in LABELS:
        t = tok(" " + lab, add_special_tokens=False).input_ids
        ids[lab] = t[0]
        print(f"label {lab!r} -> token id {t[0]} ({len(t)} token)")
    return ids


def build_model(trainable=True):
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if trainable:
        cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    return model


def tokenize_pair(tok, user, label, lab_ids, max_len=MAX_LEN):
    ids = encode(tok, user, max_len=max_len)
    target = torch.full_like(ids, -100)
    target[0, -1] = lab_ids[label]
    return ids, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=150)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=ADAPTER)
    ap.add_argument("--max_len", type=int, default=MAX_LEN)
    args = ap.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lab_ids = label_token_ids(tok)

    val = load_data("t11/day01/val.jsonl")
    random.Random(SEED).shuffle(val)

    if args.mode in ("smoke", "train"):
        train = load_data("t11/day01/train.jsonl")
        random.Random(SEED).shuffle(train)
        if args.mode == "smoke":
            args.start, args.end = 0, 3
        chunk = train[args.start:args.end]

        if args.resume and os.path.isdir(args.out):
            model = build_model(trainable=False)
            model = PeftModel.from_pretrained(model, args.out, is_trainable=True)
            print(f"resumed adapter from {args.out}")
        else:
            model = build_model()
        model.train()

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
        t0 = time.time()
        losses = []
        for i, row in enumerate(chunk):
            ids, target = tokenize_pair(tok, row["user"], row["label"], lab_ids, max_len=args.max_len)
            out = model(input_ids=ids, labels=target)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad()
            losses.append(round(float(out.loss), 4))
            if i % 10 == 0:
                print(f"step {args.start + i} loss {losses[-1]:.4f} elapsed {time.time() - t0:.0f}s", flush=True)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        secs = time.time() - t0
        name = args.out.split("/")[-1]
        json.dump(
            {"start": args.start, "end": args.end, "steps": len(chunk), "lr": args.lr,
             "max_len": args.max_len, "seconds": round(secs, 1), "losses": losses},
            open(f"t11/day02/train_chunk_{name}_{args.start}_{args.end}.json", "w"), indent=1,
        )
        print(f"chunk done: {len(chunk)} steps in {secs:.1f}s, first loss {losses[0]}, last loss {losses[-1]}")

    elif args.mode == "eval":
        results = {}
        for tag, use_adapter in (("base", False), ("tuned", True)):
            model = build_model(trainable=False)
            if use_adapter:
                model = PeftModel.from_pretrained(model, args.out)
            model.eval()
            preds, golds = [], []
            t0 = time.time()
            with torch.no_grad():
                for row in val:
                    ids = encode(tok, row["user"], max_len=args.max_len)
                    logits = model(input_ids=ids).logits[0, -1]
                    scores = {lab: float(logits[i]) for lab, i in lab_ids.items()}
                    preds.append(max(scores, key=scores.get))
                    golds.append(row["label"])
            acc = sum(p == g for p, g in zip(preds, golds)) / len(golds)
            recall = {}
            for lab in LABELS:
                idx = [i for i, g in enumerate(golds) if g == lab]
                recall[lab] = round(sum(preds[i] == lab for i in idx) / len(idx), 3) if idx else None
            confusion = {}
            for g, p in zip(golds, preds):
                confusion.setdefault(g, {}).setdefault(p, 0)
                confusion[g][p] += 1
            results[tag] = {"n": len(golds), "accuracy": round(acc, 3), "recall": recall,
                            "confusion": confusion, "seconds": round(time.time() - t0, 1),
                            "pred_counts": {lab: preds.count(lab) for lab in LABELS}}
            print(tag, json.dumps(results[tag]))
        gold_counts = {lab: results["base"]["confusion"].get(lab, {}) for lab in LABELS}
        majority = max(sum(v.values()) for v in gold_counts.values()) / results["base"]["n"]
        results["majority_baseline_accuracy"] = round(majority, 3)
        results["samples"] = []
        with torch.no_grad():
            model = PeftModel.from_pretrained(build_model(trainable=False), args.out)
            model.eval()
            for row in val[:3]:
                ids = encode(tok, row["user"], max_len=args.max_len)
                logits = model(input_ids=ids).logits[0, -1]
                scores = {lab: float(logits[i]) for lab, i in lab_ids.items()}
                results["samples"].append({"gold": row["label"], "logits": {k: round(v, 3) for k, v in scores.items()},
                                           "question_tail": row["user"][-160:]})
        results["notes"] = (f"label-token scoring, 100 val rows, fp32 CPU, LoRA r=16 on all linear layers, "
                            f"max_len {args.max_len}")
        json.dump(results, open(f"t11/day02/eval_{args.out.split('/')[-1]}.json", "w"), indent=1)
        print("majority baseline", results["majority_baseline_accuracy"])


if __name__ == "__main__":
    main()
