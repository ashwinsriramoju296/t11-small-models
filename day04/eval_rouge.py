"""Track 11 Day 4 - measure the sentence, not the label.

Days 2 and 3 showed the yes/no/maybe decision is stuck at the class prior.
The tuned model did learn to write the answer sentence shape. Day 4 measures
that claim with two real numbers instead of eyeballing samples:

  1. ROUGE-L F1 between the generated answer sentence and the gold citing
     sentence (the first sentence of PubMedQA LONG_ANSWER).
  2. Citation overlap: the share of content words in the generated sentence
     that also appear in the abstract, and the share of gold content words
     that the generated sentence covers. This tells us whether the sentence is
     copied from the given abstract or invented.

Everything is greedy generation, no sampling, so the numbers repeat.

Speed: CPU only, so the run is chunked. Each call writes a JSONL shard.

Usage:
  python eval_rouge.py --tag base  --start 0  --end 25
  python eval_rouge.py --tag tuned --out t11/day03/adapter_sft --start 0 --end 25
  python eval_rouge.py --tag tuned --out t11/day03/adapter_sft --start 25 --end 50
Then: python eval_rouge.py --tag <tag> --summarize
"""
import argparse
import json
import os
import re
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(2)
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_LEN = 320
MAX_NEW = 64
SYSTEM = (
    "You answer biomedical questions from the given abstracts. "
    "Use only the abstracts. Answer with one word first: yes, no or maybe. "
    "Then give one sentence that cites the abstract."
)
STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "was", "were", "is",
        "are", "we", "this", "that", "with", "for", "on", "by", "as", "at",
        "from", "be", "been", "it", "its", "these", "those", "has", "have",
        "had", "not", "no", "yes", "maybe", "than", "which", "their", "our"}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def content(text):
    return [w for w in words(text) if w not in STOP and len(w) > 2]


def lcs(a, b):
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l(hyp, ref):
    h, r = words(hyp), words(ref)
    if not h or not r:
        return 0.0, 0.0, 0.0
    l = lcs(h, r)
    p = l / len(h)
    rc = l / len(r)
    f = 0.0 if p + rc == 0 else 2 * p * rc / (p + rc)
    return round(p, 4), round(rc, 4), round(f, 4)


def split_answer(text):
    """First token is the label, the rest is the citing sentence."""
    parts = text.strip().split(None, 1)
    if not parts:
        return "", ""
    label = parts[0].lower().strip(".,:")
    if label not in {"yes", "no", "maybe"}:
        return "", text.strip()
    return label, (parts[1].strip() if len(parts) > 1 else "")


def overlap(hyp, ref, context):
    hc, rc = set(content(hyp)), set(content(ref))
    ctx = set(content(context))
    precision = round(sum(w in ctx for w in content(hyp)) / max(1, len(content(hyp))), 4)
    cover = round(len(hc & rc) / max(1, len(rc)), 4)
    return precision, cover


def load_val():
    rows = []
    with open("t11/day03/val_full.jsonl") as handle:
        for line in handle:
            msgs = json.loads(line)
            user = msgs[1]["content"]
            rows.append({"user": user, "answer": msgs[2]["content"].strip(),
                         "abstract": user.split("\n\nQuestion:")[0]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default="t11/day03/adapter_sft")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=25)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()

    shard_dir = "t11/day04"
    os.makedirs(shard_dir, exist_ok=True)
    if args.summarize:
        summarize(args.tag)
        return

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if args.tag == "tuned":
        model = PeftModel.from_pretrained(model, args.out)
    model.eval()

    rows = load_val()[args.start:args.end]
    path = os.path.join(shard_dir, "gen_{}_{}_{}.jsonl".format(args.tag, args.start, args.end))
    t0 = time.time()
    with open(path, "w") as out, torch.no_grad():
        for i, row in enumerate(rows, args.start):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["user"]}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt",
                      truncation=True, max_length=MAX_LEN).input_ids
            gen = model.generate(input_ids=ids, max_new_tokens=MAX_NEW, do_sample=False,
                                 pad_token_id=tok.eos_token_id,
                                 no_repeat_ngram_size=4)
            text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
            gold_label, gold_sent = split_answer(row["answer"])
            pred_label, pred_sent = split_answer(text)
            p, r, f = rouge_l(pred_sent, gold_sent)
            prec, cover = overlap(pred_sent, gold_sent, row["abstract"])
            rec = {"idx": i, "gold_label": gold_label, "pred_label": pred_label,
                   "gold_sent": gold_sent, "gen_sent": pred_sent,
                   "rouge_l_p": p, "rouge_l_r": r, "rouge_l_f": f,
                   "ground_precision": prec, "gold_cover": cover,
                   "raw": text, "sec": round(time.time() - t0, 1)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
    print("wrote", path, "rows", len(rows), "sec", round(time.time() - t0, 1))


def summarize(tag):
    rows = []
    for name in sorted(os.listdir("t11/day04")):
        if name.startswith("gen_{}_".format(tag)) and name.endswith(".jsonl"):
            for line in open(os.path.join("t11/day04", name)):
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    seen, uniq = set(), []
    for r in rows:
        if r["idx"] not in seen:
            seen.add(r["idx"])
            uniq.append(r)
    uniq.sort(key=lambda r: r["idx"])
    n = len(uniq)
    mean = lambda key: round(sum(r[key] for r in uniq) / n, 4) if n else 0.0
    empty = sum(1 for r in uniq if not r["gen_sent"])
    result = {
        "tag": tag, "n": n,
        "rouge_l_f": mean("rouge_l_f"),
        "rouge_l_p": mean("rouge_l_p"),
        "rouge_l_r": mean("rouge_l_r"),
        "ground_precision": mean("ground_precision"),
        "gold_cover": mean("gold_cover"),
        "empty_sentences": empty,
        "samples": [{"gold_label": r["gold_label"], "pred_label": r["pred_label"],
                     "gold_sent": r["gold_sent"], "gen_sent": r["gen_sent"],
                     "rouge_l_f": r["rouge_l_f"]} for r in uniq[:8]],
    }
    out = "t11/day04/rouge_{}.json".format(tag)
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps({k: result[k] for k in ("tag", "n", "rouge_l_f", "ground_precision",
                                             "gold_cover", "empty_sentences")}, indent=1))


if __name__ == "__main__":
    main()
