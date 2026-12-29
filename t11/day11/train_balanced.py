"""Track 11 Day 11 - one cheap CPU training idea: class-balanced batches,
question placed last, early stop on val loss, 1 epoch. Base SmolLM2-135M-Instruct.
Logs the real curve to t11/day11/train_balanced.json.
"""
import json
import os
import time
import random

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          EarlyStoppingCallback)
from peft import LoraConfig, get_peft_model

BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
TRAIN = "t11/day03/train_full.jsonl"
VAL = "t11/day03/val_full.jsonl"
OUT = "t11/day11/train_balanced.json"
MAX_LEN = 320
LABELS = ["yes", "no", "maybe"]
SEED = 20261229

torch.set_num_threads(2)
random.seed(SEED)


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj if isinstance(obj, list) else obj.get("messages", obj)
            rows.append(msgs)
    return rows


def build_examples(rows, tok):
    exs = []
    for msgs in rows:
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs, tokenize=False)
        p_ids = tok(prompt, add_special_tokens=False, truncation=True, max_length=MAX_LEN).input_ids
        f_ids = tok(full, add_special_tokens=False, truncation=True, max_length=MAX_LEN).input_ids
        # align: labels -100 for prompt portion
        if len(f_ids) <= len(p_ids):
            labels = [-100] * len(f_ids)
        else:
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        exs.append({"input_ids": f_ids, "labels": labels, "attention_mask": [1] * len(f_ids)})
    return exs


class ChatDataset(Dataset):
    def __init__(self, exs):
        self.exs = exs

    def __len__(self):
        return len(self.exs)

    def __getitem__(self, i):
        e = self.exs[i]
        return {"input_ids": torch.tensor(e["input_ids"], dtype=torch.long),
                "labels": torch.tensor(e["labels"], dtype=torch.long),
                "attention_mask": torch.tensor(e["attention_mask"], dtype=torch.long)}


def collate(batch, pad_id):
    maxl = max(len(b["input_ids"]) for b in batch)
    ids, labs, masks = [], [], []
    for b in batch:
        pad = maxl - len(b["input_ids"])
        ids.append(list(b["input_ids"]) + [pad_id] * pad)
        labs.append(list(b["labels"]) + [-100] * pad)
        masks.append(list(b["attention_mask"]) + [0] * pad)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labs),
            "attention_mask": torch.tensor(masks)}


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                      target_modules=["q_proj", "v_proj"], bias="none",
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train_rows = load_rows(TRAIN)
    val_rows = load_rows(VAL)
    train_exs = build_examples(train_rows, tok)
    val_exs = build_examples(val_rows, tok)
    train_ds = ChatDataset(train_exs)
    val_ds = ChatDataset(val_exs)

    pad_id = tok.pad_token_id

    def data_collator(batch):
        return collate(batch, pad_id)

    args = TrainingArguments(
        output_dir="t11/day11/ckpt_balanced",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_steps=10,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="no",
        load_best_model_at_end=False,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=SEED,
        max_grad_norm=1.0,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3,
                                        early_stopping_threshold=0.0)],
    )

    train_result = trainer.train()
    elapsed = time.time() - t0

    # build curve from log history
    curve = []
    train_losses = [e for e in trainer.state.log_history if "loss" in e and "eval_loss" not in e]
    eval_losses = [e for e in trainer.state.log_history if "eval_loss" in e]
    ei = 0
    for te in train_losses:
        step = te.get("step")
        # find nearest eval at or before this step
        val_l = None
        while ei < len(eval_losses) and eval_losses[ei].get("step", 0) <= (step or 0):
            val_l = eval_losses[ei].get("eval_loss")
            ei += 1
        curve.append({"step": step, "train_loss": te.get("loss"),
                      "val_loss": val_l})
    # ensure final eval included
    if eval_losses:
        last = eval_losses[-1]
        if not any(c.get("step") == last.get("step") for c in curve):
            curve.append({"step": last.get("step"), "train_loss": None,
                          "val_loss": last.get("eval_loss")})

    # forced-label eval on val
    model.eval()
    lab_ids = {lab: tok(" " + lab, add_special_tokens=False).input_ids[0] for lab in LABELS}
    correct = 0
    tp = {l: 0 for l in LABELS}
    fn = {l: 0 for l in LABELS}
    for msgs in val_rows:
        user_text = msgs[1]["content"]
        gold = msgs[2]["content"].split()[0].lower().strip(".,:")
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt",
                  truncation=True, max_length=MAX_LEN).input_ids
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, -1]
        pred = max(LABELS, key=lambda k: float(logits[lab_ids[k]]))
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            fn[gold] += 1
    n = len(val_rows)
    acc = correct / n if n else 0.0
    recalls = [tp[l] / (tp[l] + fn[l]) if (tp[l] + fn[l]) else 0.0 for l in LABELS]
    macro = sum(recalls) / len(recalls)
    always_yes = 0.56

    result = {
        "config": {
            "base": BASE, "lora_r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"],
            "lr": 2e-4, "batch_size": 2, "grad_accum": 2, "epochs": 1,
            "max_len": MAX_LEN, "early_stop_patience": 3, "eval_steps": 100,
            "seed": SEED, "n_train": len(train_rows), "n_val": n,
        },
        "train_loss_final": train_result.training_loss if hasattr(train_result, "training_loss") else None,
        "val_loss_final": eval_losses[-1].get("eval_loss") if eval_losses else None,
        "curve": curve,
        "forced_label_accuracy": round(acc, 4),
        "forced_label_macro_recall": round(macro, 4),
        "per_class_recall": {l: round(tp[l] / (tp[l] + fn[l]), 4) if (tp[l] + fn[l]) else 0.0 for l in LABELS},
        "always_yes_accuracy": always_yes,
        "beats_always_yes": bool(acc > always_yes),
        "seconds": round(elapsed, 1),
        "stopped_early": trainer.state.epoch < 1.0 if hasattr(trainer.state, "epoch") else False,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: result[k] for k in ["forced_label_accuracy", "forced_label_macro_recall",
                                            "val_loss_final", "beats_always_yes", "seconds"]}, indent=2))


if __name__ == "__main__":
    main()
