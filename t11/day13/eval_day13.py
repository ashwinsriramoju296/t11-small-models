"""Track 11 Day 13 - evaluate the prior-corrected served path on 100 val rows.

Reuses t11/day12/serve.py (extractive picker + few-shot label scores).
Applies the logit adjustment from prior_adjust.py with the cross-fit alpha.
Reports accuracy, per-class recall, macro recall, sentence ROUGE-L F1,
and serving latency (mean/p95 ms per row). Writes t11/day13/eval_day13.json.
"""
import json
import os
import sys
import time
import platform

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "t11", "day12"))
sys.path.insert(0, os.path.join(ROOT, "t11", "day13"))
import serve  # noqa: E402
import prior_adjust as pa  # noqa: E402

VAL = os.path.join(ROOT, "t11", "day03", "val_full.jsonl")
OUT = os.path.join(ROOT, "t11", "day13", "eval_day13.json")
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


def cpu_description():
    info = {}
    try:
        with open("/proc/cpuinfo") as f:
            lines = f.readlines()
        def get(key):
            vals = [l.split(":", 1)[1].strip() for l in lines if l.startswith(key)]
            return vals[0] if vals else None
        info["vendor"] = get("vendor_id")
        info["model_name"] = get("model name")
        info["cpu_family"] = get("cpu family")
        info["model"] = get("model")
        info["stepping"] = get("stepping")
        info["cache_size"] = get("cache size")
        info["mhz"] = get("cpu MHz")
        info["logical_cores"] = sum(1 for l in lines if l.startswith("processor"))
    except Exception:
        info["model_name"] = platform.processor()
        info["logical_cores"] = os.cpu_count()
    info["platform"] = platform.platform()
    info["python"] = platform.python_version()
    info["torch"] = None
    try:
        import torch
        info["torch"] = torch.__version__
    except Exception:
        pass
    return info


def main():
    # cross-fit alpha (cached)
    cf = pa.cross_fit()
    alpha = cf["chosen_alpha"]

    serve.init_model()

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
    latencies = []

    for row in rows:
        msgs = row if isinstance(row, list) else row["messages"]
        user_text = msgs[1]["content"]
        gold_first = msgs[2]["content"].split()
        gold_label = gold_first[0].lower().strip(".,:")
        gold_sentence = " ".join(gold_first[1:])

        payload = {"model": "t11-day13-served-prior-corrected",
                   "messages": [{"role": "system", "content": msgs[0]["content"]},
                                {"role": "user", "content": user_text}]}

        t0 = time.perf_counter()
        reply, meta = serve.handle_chat(payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(dt_ms)

        content = reply["choices"][0]["message"]["content"]
        parts = content.split(None, 1)
        ret_label_raw = parts[0].lower().strip(".,:") if parts else ""
        ret_sentence = parts[1].strip() if len(parts) > 1 else ""
        # prior-corrected label from scores
        scores = meta.get("label_scores")
        if scores is not None:
            adj_pred = pa.predict(scores, alpha)
        else:
            adj_pred = ret_label_raw
        is_valid = adj_pred in LABELS and len(ret_sentence) > 0
        if is_valid:
            valid += 1
        if adj_pred == gold_label:
            correct += 1
        tp[gold_label] += 1 if adj_pred == gold_label else 0
        fn[gold_label] += 0 if adj_pred == gold_label else 1
        rlf = rouge_l_f1(ret_sentence, gold_sentence)
        rouge_sum += rlf
        n += 1
        per.append({
            "gold_label": gold_label,
            "prior_corrected_label": adj_pred,
            "label_match": adj_pred == gold_label,
            "rouge_l_f1": round(rlf, 4),
            "scores": [round(x, 2) for x in scores] if scores else None,
        })

    recalls = {}
    for l in LABELS:
        denom = tp[l] + fn[l]
        recalls[l] = tp[l] / denom if denom else 0.0
    macro_recall = sum(recalls.values()) / len(recalls)

    # latency stats
    lat_sorted = sorted(latencies)
    mean_ms = sum(latencies) / len(latencies)
    p95_idx = int(0.95 * len(latencies)) - 1
    p95_idx = max(0, min(len(latencies) - 1, p95_idx))
    p95_ms = lat_sorted[p95_idx]
    # use nearest-rank p95
    import math as _m
    rank = _m.ceil(0.95 * len(latencies))
    rank = min(rank, len(latencies))
    p95_ms = lat_sorted[rank - 1]

    result = {
        "n": n,
        "chosen_alpha": alpha,
        "label_accuracy": round(correct / n, 4) if n else 0.0,
        "macro_recall": round(macro_recall, 4),
        "per_class_recall": {l: round(recalls[l], 4) for l in LABELS},
        "rouge_l_f1_sentence": round(rouge_sum / n, 4) if n else 0.0,
        "valid_format_count": valid,
        "valid_format_rate": round(valid / n, 4) if n else 0.0,
        "latency_ms_per_row": {
            "mean": round(mean_ms, 2),
            "p95": round(p95_ms, 2),
            "min": round(min(latencies), 2),
            "max": round(max(latencies), 2),
        },
        "cpu": cpu_description(),
        "cross_fit_summary": {
            "alphas": cf["alphas"],
            "chosen_alpha": cf["chosen_alpha"],
            "avg_macro_recall_by_alpha": {str(a): round(cf["per_alpha"][str(a)]["avg_macro_recall"], 4) for a in cf["alphas"]},
        },
        "rows": per,
        "comparison": {
            "always_yes_baseline": {"label_accuracy": 0.56, "macro_recall": 0.333,
                                    "per_class_recall": {"yes": 1.0, "no": 0.0, "maybe": 0.0}},
            "base_forced_label": {"label_accuracy": 0.36, "macro_recall": 0.3571,
                                  "per_class_recall": {"yes": 0.2143, "no": 0.8571, "maybe": 0.0}},
            "day12_fewshot_path": {"label_accuracy": 0.44, "macro_recall": 0.3571,
                                    "per_class_recall": {"yes": 0.5, "no": 0.5714, "maybe": 0.0}},
            "day13_prior_corrected": {"label_accuracy": round(correct / n, 4) if n else 0.0,
                                      "macro_recall": round(macro_recall, 4),
                                      "per_class_recall": {l: round(recalls[l], 4) for l in LABELS}},
            "rouge_l_f1_sentence_all": 0.2378,
        },
    }

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
