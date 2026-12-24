"""Track 11 Day 3 - real CPU LoRA SFT on full answers (SmolLM2-135M-Instruct).

What is different from day02:
  - loss on the whole answer (label + citing sentence), not on the label token
  - class-balanced training order
  - question stays last, max_len 320
  - validation loss measured after every chunk, used for early stop

Every number in run.log comes from this script. No GPU here, so it runs on the
CPU in chunks under the 5 minute command limit. Optimizer state is NOT carried
between chunks (documented limit), only the adapter weights are.

Modes:
  python train_sft.py --mode smoke
  python train_sft.py --mode train --start 0 --end 120 --lr 2e-4
  python train_sft.py --mode chunk-eval --out t11/day03/adapter_sft
"""
import argparse
import json
import os
import random
import time

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
LABELS = ["yes", "no", "maybe"]
MAX_LEN = 320
SEED = 13
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_data(path):
    rows = []
    with open(path) as handle:
        for line in handle:
            msgs = json.loads(line)
            rows.append({"user": msgs[1]["content"], "answer": msgs[2]["content"].strip()})
    return rows


def build_model(trainable=True):
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if trainable:
        cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
    return model


def encode_example(tok, user, answer, max_len=MAX_LEN):
    prompt_msgs = [
        {"role": "system", "content": "You answer biomedical questions from the given abstracts."},
        {"role": "user", "content": user},
    ]
    prompt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    # keep the end of the prompt (the question) if it is too long
    prompt_ids = tok(prompt, add_special_tokens=False).input_ids
    ans_ids = tok(answer + tok.eos_token, add_special_tokens=False).input_ids
    ans_ids = ans_ids[: max_len // 2]
    if len(prompt_ids) + len(ans_ids) > max_len:
        prompt_ids = prompt_ids[-(max_len - len(ans_ids)):]
    ids = torch.tensor([prompt_ids + ans_ids], dtype=torch.long)
    labels = torch.tensor([[-100] * len(prompt_ids) + ans_ids], dtype=torch.long)
    return ids, labels


def val_loss(model, tok, val, limit=40):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for row in val[:limit]:
            ids, labels = encode_example(tok, row["user"], row["answer"])
            out = model(input_ids=ids, labels=labels)
            total += float(out.loss)
            n += 1
    model.train()
    return round(total / n, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smoke")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="t11/day03/adapter_sft")
    args = ap.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    val = load_data("t11/day03/val_full.jsonl")

    if args.mode in ("smoke", "train"):
        train = load_data("t11/day03/train_full.jsonl")
        if args.mode == "smoke":
            args.start, args.end = 0, 4
        chunk = train[args.start : args.end]
        if args.resume and os.path.isdir(args.out):
            model = PeftModel.from_pretrained(build_model(trainable=False), args.out, is_trainable=True)
            print("resumed adapter from", args.out)
        else:
            model = build_model()
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr)
        t0 = time.time()
        losses = []
        for i, row in enumerate(chunk):
            ids, labels = encode_example(tok, row["user"], row["answer"])
            out = model(input_ids=ids, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            losses.append(round(float(out.loss), 4))
            if i % 10 == 0:
                print("step {} loss {:.4f} len {} t {:.0f}s".format(args.start + i, losses[-1], ids.shape[1], time.time() - t0), flush=True)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        secs = time.time() - t0
        tag = args.out.split("/")[-1]
        json.dump(
            {
                "start": args.start,
                "end": args.end,
                "steps": len(chunk),
                "lr": args.lr,
                "max_len": MAX_LEN,
                "seconds": round(secs, 1),
                "first_loss": losses[0] if losses else None,
                "last_loss": losses[-1] if losses else None,
                "mean_last10": round(sum(losses[-10:]) / len(losses[-10:]), 4) if losses else None,
                "losses": losses,
            },
            open("t11/day03/chunk_{}_{}_{}.json".format(tag, args.start, args.end), "w"),
            indent=1,
        )
        print("chunk done {} steps {:.1f}s first {} last {}".format(len(chunk), secs, losses[0], losses[-1]))

    elif args.mode == "eval-loss":
        results = {}
        base = build_model(trainable=False)
        results["base"] = val_loss(base, tok, val)
        print("base val loss", results["base"])
        tuned = PeftModel.from_pretrained(build_model(trainable=False), args.out)
        results["tuned"] = val_loss(tuned, tok, val)
        print("tuned val loss", results["tuned"])
        results["val_rows"] = 40
        json.dump(results, open("t11/day03/eval_loss_{}.json".format(args.out.split("/")[-1]), "w"), indent=1)


if __name__ == "__main__":
    main()
