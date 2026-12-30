"""Track 11 Day 12 - measure the served path on the 100 val rows.

In-process evaluation of t11/day12/serve.py (extractive overlap picker +
few-shot label, base model on CPU). Writes t11/day12/eval_served.json.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "t11", "day12"))
import serve  # noqa: E402

VAL = os.path.join(ROOT, "t11", "day03", "val_full.jsonl")
OUT = os.path.join(ROOT, "t11", "day12", "eval_served.json")
LABELS = ["yes", "no", "maybe"]


def words(text):
    import re
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def rouge_l_f1(hyp, ref):
    h = words(hyp)
    r = words(ref)
    if not h or not r:
        return 0.0
    m, n = len(h), len(r)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        cur = [0] * (n + 1)
        for j in range(1, n + 1):
            if h[i - 1] == r[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[n]
    prec = lcs / len(h)
    rec = lcs / len(r)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def main():
    rows = []
    with open(VAL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                rows.append(obj if isinstance(obj, list) else obj.get("messages", obj))

    per = []
    tp = {l: 0 for l in LABELS}
    fn = {l: 0 for l in LABELS}
    correct = 0
    valid = 0
    rouge_sum = 0.0
    n = 0
    for row in rows:
        msgs = row if isinstance(row, list) else row["messages"]
        user_text = msgs[1]["content"]
        gold_first = msgs[2]["content"].split()
        gold_label = gold_first[0].lower().strip(".,:")
        gold_sentence = " ".join(gold_first[1:])
        payload = {"model": "t11-day12-served-picker-fewshot",
                   "messages": [{"role": "system", "content": msgs[0]["content"]},
                                {"role": "user", "content": user_text}]}
        reply, meta = serve.handle_chat(payload)
        content = reply["choices"][0]["message"]["content"]
        parts = content.split(None, 1)
        ret_label = parts[0].lower().strip(".,:") if parts else ""
        ret_sentence = parts[1].strip() if len(parts) > 1 else ""
        is_valid = ret_label in LABELS and len(ret_sentence) > 0
        if is_valid:
            valid += 1
        if ret_label == gold_label:
            correct += 1
        tp[gold_label] += 1 if ret_label == gold_label else 0
        fn[gold_label] += 0 if ret_label == gold_label else 1
        rlf = rouge_l_f1(ret_sentence, gold_sentence)
        rouge_sum += rlf
        n += 1
        per.append({
            "gold_label": gold_label,
            "returned_label": ret_label,
            "label_match": ret_label == gold_label,
            "valid_format": is_valid,
            "rouge_l_f1": round(rlf, 4),
        })

    recalls = {}
    for l in LABELS:
        denom = tp[l] + fn[l]
        recalls[l] = tp[l] / denom if denom else 0.0
    macro_recall = sum(recalls.values()) / len(recalls)

    result = {
        "n": n,
        "label_accuracy": round(correct / n, 4) if n else 0.0,
        "macro_recall": round(macro_recall, 4),
        "per_class_recall": {l: round(recalls[l], 4) for l in LABELS},
        "rouge_l_f1_sentence": round(rouge_sum / n, 4) if n else 0.0,
        "valid_format_count": valid,
        "valid_format_rate": round(valid / n, 4) if n else 0.0,
        "samples": per[:3],
        "comparison": {
            "always_yes_baseline": {"label_accuracy": 0.56, "macro_recall": 0.333,
                                    "per_class_recall": {"yes": 1.0, "no": 0.0, "maybe": 0.0}},
            "base_forced_label": {"label_accuracy": 0.36, "macro_recall": 0.3571,
                                  "per_class_recall": {"yes": 0.2143, "no": 0.8571, "maybe": 0.0}},
            "tuned_adapter_raw_argmax_day09": {"label_accuracy": 0.32, "macro_recall": 0.358,
                                                "per_class_recall": {"yes": 0.036, "no": 0.967, "maybe": 0.071}},
            "rouge_l_f1_sentence_all": 0.2378,
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
