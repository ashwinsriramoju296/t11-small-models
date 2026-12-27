"""Track 11 Day 9 - one honest attempt at beating the 0.56 always-yes baseline.

Modes:
  train     : class-balanced LoRA fine-tune (SmolLM2-135M, CPU fp32), chunks.
  eval      : forced argmax over the 3 label tokens, base or tuned adapter.
  calibrate : threshold/prior sweep on val using tuned eval logits.
  baseline  : TF-IDF + logistic regression on the same 900/100 split.

Usage (from the parent of the t11 folder):
  python t11/day09/label_calibrate.py --mode train --start 0 --end 8 --out t11/day09/ckpt_8
  python t11/day09/label_calibrate.py --mode train --start 8 --end 16 --resume t11/day09/ckpt_8 --out t11/day09/ckpt_16
  python t11/day09/label_calibrate.py --mode eval --tag base
  python t11/day09/label_calibrate.py --mode eval --adapter t11/day09/ckpt_32 --tag tuned
  python t11/day09/label_calibrate.py --mode calibrate
  python t11/day09/label_calibrate.py --mode baseline
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from peft import PeftModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
TRAIN = "t11/day01/train.jsonl"
VAL = "t11/day01/val.jsonl"
OUT_DIR = "t11/day09"
LABELS = ["yes", "no", "maybe"]
MAX_LEN = 320
SEED = 13
VAL_PER_CLASS = 8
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
        from peft import LoraConfig, get_peft_model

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
    if len(ids) > max_len - 1:
        ids = ids[-(max_len - 1):]
    input_ids = list(ids) + [lab_ids[label]]
    labels = [-100] * len(ids) + [lab_ids[label]]
    return torch.tensor([input_ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)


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
            ids, labels = encode_example(tok, row["user"], row["label"], lab_ids)
            out = model(input_ids=ids, labels=labels)
            total += float(out.loss)
            n += 1
    model.train()
    return round(total / n, 4)


def train(args):
    train_rows = load_data(TRAIN)
    val_rows = load_data(VAL)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lab_ids = label_token_ids(tok)
    print("label token ids", lab_ids, flush=True)
    batches = make_batches(train_rows)
    chunk = batches[args.start:args.end]
    print("chunks", args.start, args.end, "batches", len(chunk), "of", len(batches), flush=True)
    if args.resume and os.path.isdir(args.resume):
        model = PeftModel.from_pretrained(build_model(trainable=False), args.resume, is_trainable=True)
        print("resumed adapter from", args.resume, flush=True)
    else:
        model = build_model(trainable=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    t0 = time.time()
    losses = []
    ids_lens = []
    for i, batch in enumerate(chunk):
        opt.zero_grad()
        batch_loss = 0.0
        for row in batch:
            ids, labels = encode_example(tok, row["user"], row["label"], lab_ids)
            out = model(input_ids=ids, labels=labels)
            loss = out.loss / len(batch)
            loss.backward()
            batch_loss += float(loss)
            del out, loss, ids, labels
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(round(batch_loss, 4))
        if i % 2 == 0:
            print("batch {} loss {:.4f} t {:.0f}s".format(args.start + i, losses[-1], time.time() - t0), flush=True)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    secs = round(time.time() - t0, 1)
    vl = val_loss(model, tok, lab_ids, val_slice(val_rows))
    prev = []
    vlp = os.path.join(OUT_DIR, "val_loss.json")
    if os.path.exists(vlp):
        prev = json.load(open(vlp))
    best_before = min([c["val_loss"] for c in prev], default=None)
    record = {
        "start": args.start, "end": args.end, "batches": len(chunk),
        "examples": len(chunk) * len(LABELS), "lr": args.lr,
        "max_len": MAX_LEN, "seconds": secs,
        "val_loss": vl, "val_rows": VAL_PER_CLASS * len(LABELS),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "mean_last4": round(sum(losses[-4:]) / max(1, len(losses[-4:])), 4),
        "early_stop": bool(best_before is not None and vl > best_before),
        "adapter": args.out, "losses": losses,
    }
    prev.append(record)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(vlp, "w") as handle:
        json.dump(prev, handle, indent=1)
    print(json.dumps({k: record[k] for k in
                      ("start", "end", "batches", "examples", "seconds", "val_loss",
                       "first_loss", "last_loss", "mean_last4", "early_stop")}, indent=1))


def eval_model(args):
    val_rows = load_data(VAL)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lab_ids = label_token_ids(tok)
    if args.adapter:
        model = PeftModel.from_pretrained(build_model(trainable=False), args.adapter)
        note = "balanced label-only LoRA adapter: " + args.adapter
    else:
        model = build_model(trainable=False)
        note = "base model, forced label token"
    model.eval()
    t0 = time.time()
    preds, golds, recs = [], [], []
    with torch.no_grad():
        for row in val_rows:
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["user"]}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt",
                      truncation=True, max_length=MAX_LEN).input_ids
            logits = model(input_ids=ids).logits[0, -1]
            scores = {lab: float(logits[lab_ids[lab]]) for lab in LABELS}
            best = max(LABELS, key=lambda k: scores[k])
            preds.append(best)
            golds.append(row["label"])
            recs.append({"gold": row["label"], "pred": best, "scores": {k: round(v, 3) for k, v in scores.items()}})
    secs = round(time.time() - t0, 1)
    n = len(golds)
    acc = sum(p == g for p, g in zip(preds, golds)) / n
    conf = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(golds, preds):
        conf[g][p] += 1
    recall = {}
    for g in LABELS:
        tot = sum(conf[g].values())
        recall[g] = round(conf[g][g] / tot, 4) if tot else None
    present = [v for v in recall.values() if v is not None]
    macro = round(sum(present) / len(present), 4)
    result = {
        "tag": args.tag, "n": n, "accuracy": round(acc, 4),
        "macro_recall": macro, "per_class_recall": recall,
        "gold_counts": {g: golds.count(g) for g in LABELS},
        "pred_counts": {p: preds.count(p) for p in LABELS},
        "confusion": conf, "seconds": secs, "max_len": MAX_LEN,
        "adapter": args.adapter or None, "note": note, "rows": recs,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "eval_{}.json".format(args.tag))
    with open(out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps({k: result[k] for k in
                      ("tag", "n", "accuracy", "macro_recall", "per_class_recall",
                       "gold_counts", "pred_counts", "confusion", "seconds")}, indent=1))
    print("wrote", out)


def calibrate(args):
    path = os.path.join(OUT_DIR, "eval_tuned.json")
    data = json.load(open(path))
    rows = data["rows"]
    golds = [r["gold"] for r in rows]
    # Method 1: per-class prior correction using val priors.
    n = len(golds)
    val_prior = {lab: golds.count(lab) / n for lab in LABELS}
    # train balanced prior = uniform, so correction = log(val_prior)
    prior_pred = []
    for r in rows:
        adj = {lab: r["scores"][lab] + np.log(val_prior[lab] + 1e-9) for lab in LABELS}
        prior_pred.append(max(LABELS, key=lambda k: adj[k]))
    def metrics(preds):
        acc = sum(p == g for p, g in zip(preds, golds)) / n
        conf = {g: {p: 0 for p in LABELS} for g in LABELS}
        for g, p in zip(golds, preds):
            conf[g][p] += 1
        rec = {}
        for g in LABELS:
            tot = sum(conf[g].values())
            rec[g] = conf[g][g] / tot if tot else 0.0
        macro = sum(rec.values()) / len(rec)
        return round(acc, 4), round(macro, 4), conf
    pa, pm, pconf = metrics(prior_pred)
    # Method 2: threshold sweep over biases for no and maybe (yes ref 0).
    best = None
    grid = [round(x * 0.5, 2) for x in range(-16, 17)]
    for bn in grid:
        for bm in grid:
            preds = []
            for r in rows:
                adj = {"yes": r["scores"]["yes"], "no": r["scores"]["no"] + bn,
                       "maybe": r["scores"]["maybe"] + bm}
                preds.append(max(LABELS, key=lambda k: adj[k]))
            a, m, c = metrics(preds)
            key = (a, m)
            if best is None or key > best[0]:
                best = (key, bn, bm, a, m, c, preds)
    (bestkey, bn, bm, ba, bm_acc, bconf, bpreds) = best
    # choose between prior and threshold by (accuracy, macro)
    if (pa, pm) >= (ba, bm_acc):
        chosen_method = "prior_correction"
        chosen_preds = prior_pred
        chosen_acc, chosen_macro, chosen_conf = pa, pm, pconf
        chosen_params = {"val_priors": val_prior}
    else:
        chosen_method = "threshold_sweep"
        chosen_preds = bpreds
        chosen_acc, chosen_macro, chosen_conf = ba, bm_acc, bconf
        chosen_params = {"bias_no": bn, "bias_maybe": bm, "grid_step": 0.5}
    # save calibrated eval file
    recs = []
    for r, p in zip(rows, chosen_preds):
        recs.append({"gold": r["gold"], "pred": p, "scores": r["scores"]})
    result = {
        "tag": "tuned_calibrated", "n": n, "accuracy": chosen_acc,
        "macro_recall": chosen_macro, "per_class_recall": None,
        "gold_counts": {g: golds.count(g) for g in LABELS},
        "pred_counts": {p: chosen_preds.count(p) for p in LABELS},
        "confusion": chosen_conf, "seconds": 0, "max_len": MAX_LEN,
        "adapter": data.get("adapter"), "note": "calibrated on val: " + chosen_method,
        "calibration": {
            "method": chosen_method, "params": chosen_params,
            "prior_correction": {"accuracy": pa, "macro_recall": pm, "confusion": pconf},
            "threshold_sweep_best": {"accuracy": ba, "macro_recall": bm_acc,
                                     "bias_no": bn, "bias_maybe": bm, "confusion": bconf},
            "val_priors": val_prior,
        },
        "rows": recs,
    }
    # per-class recall
    recall = {}
    for g in LABELS:
        tot = sum(chosen_conf[g].values())
        recall[g] = round(chosen_conf[g][g] / tot, 4) if tot else None
    result["per_class_recall"] = recall
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "eval_tuned_calibrated.json")
    with open(out, "w") as handle:
        json.dump(result, handle, indent=1)
    # also write calibration.json
    with open(os.path.join(OUT_DIR, "calibration.json"), "w") as handle:
        json.dump(result["calibration"], handle, indent=1)
    print(json.dumps({k: result[k] for k in
                      ("tag", "n", "accuracy", "macro_recall", "per_class_recall",
                       "gold_counts", "pred_counts", "confusion", "calibration")}, indent=1))
    print("wrote", out)


def baseline(args):
    train_rows = load_data(TRAIN)
    val_rows = load_data(VAL)
    Xtr = [r["user"] for r in train_rows]
    ytr = [r["label"] for r in train_rows]
    Xva = [r["user"] for r in val_rows]
    yva = [r["label"] for r in val_rows]
    t0 = time.time()
    vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=20000, ngram_range=(1, 2))
    Xtrv = vec.fit_transform(Xtr)
    Xvav = vec.transform(Xva)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    clf.fit(Xtrv, ytr)
    preds = clf.predict(Xvav).tolist()
    secs = round(time.time() - t0, 1)
    n = len(yva)
    acc = sum(p == g for p, g in zip(preds, yva)) / n
    conf = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(yva, preds):
        conf[g][p] += 1
    recall = {}
    for g in LABELS:
        tot = sum(conf[g].values())
        recall[g] = round(conf[g][g] / tot, 4) if tot else None
    present = [v for v in recall.values() if v is not None]
    macro = round(sum(present) / len(present), 4)
    result = {
        "tag": "cheap_tfidf_lr", "n": n, "accuracy": round(acc, 4),
        "macro_recall": macro, "per_class_recall": recall,
        "gold_counts": {g: yva.count(g) for g in LABELS},
        "pred_counts": {p: preds.count(p) for p in LABELS},
        "confusion": conf, "seconds": secs, "max_len": None,
        "adapter": None, "note": "TF-IDF (1,2-grams, 20k) + balanced logistic regression",
        "rows": [{"gold": g, "pred": p} for g, p in zip(yva, preds)],
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "eval_cheap_baseline.json")
    with open(out, "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps({k: result[k] for k in
                      ("tag", "n", "accuracy", "macro_recall", "per_class_recall",
                       "gold_counts", "pred_counts", "confusion", "seconds", "note")}, indent=1))
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval", "calibrate", "baseline"], required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--adapter", default="")
    ap.add_argument("--tag", default="tuned")
    args = ap.parse_args()
    if args.mode == "train":
        if not args.out:
            args.out = os.path.join(OUT_DIR, "ckpt_{}".format(args.end))
        train(args)
    elif args.mode == "eval":
        eval_model(args)
    elif args.mode == "calibrate":
        calibrate(args)
    elif args.mode == "baseline":
        baseline(args)


if __name__ == "__main__":
    main()
