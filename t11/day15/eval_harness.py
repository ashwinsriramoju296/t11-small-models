#!/usr/bin/env python3
"""T11 D15 evaluation harness.

One interface for every run. Input is a JSON file:

{
  "run": "day13",                 # optional label
  "split": "val",                 # optional label
  "labels": ["yes","no","maybe"], # optional, default yes/no/maybe
  "gold": ["no", "yes", ...],    # required
  "pred": ["no", "yes", ...],    # required
  "latency_ms": [1.2, 3.4, ...]  # optional per-row latencies in ms
  "latency_summary": {...}       # optional saved aggregate (used if no array)
}

Usage:
  python eval_harness.py INPUT.json [--out OUT.json]
  python eval_harness.py --input INPUT.json --out OUT.json

It prints the metrics JSON to stdout and writes OUT.json if given.
Metrics: accuracy, balanced_accuracy, per-class precision and recall,
macro_recall, macro_precision, confusion matrix, always-yes base rate,
latency mean and p95.
"""
import argparse
import json
import math
import os
import sys

DEFAULT_LABELS = ["yes", "no", "maybe"]


def compute(gold, pred, labels, latency):
    n = len(gold)
    if len(pred) != n:
        raise ValueError("gold and pred length mismatch: %d vs %d" % (n, len(pred)))
    k = len(labels)
    idx = {lab: i for i, lab in enumerate(labels)}
    for g in gold:
        if g not in idx:
            raise ValueError("unknown gold label: %r" % g)
    for p in pred:
        if p not in idx:
            raise ValueError("unknown pred label: %r" % p)

    # confusion matrix: rows = gold, cols = pred
    cm = [[0] * k for _ in range(k)]
    for g, p in zip(gold, pred):
        cm[idx[g]][idx[p]] += 1

    precision = {}
    recall = {}
    for i, lab in enumerate(labels):
        tp = cm[i][i]
        col_sum = sum(cm[r][i] for r in range(k))
        row_sum = sum(cm[i][c] for c in range(k))
        precision[lab] = (tp / col_sum) if col_sum > 0 else 0.0
        recall[lab] = (tp / row_sum) if row_sum > 0 else 0.0

    acc = sum(1 for g, p in zip(gold, pred) if g == p) / n
    balanced_acc = sum(recall[lab] for lab in labels) / k
    macro_recall = balanced_acc
    macro_precision = sum(precision[lab] for lab in labels) / k

    yes_count = sum(1 for g in gold if g == "yes")
    base_rate = yes_count / n

    lat_summary = None
    if latency is not None and len(latency) == n and n > 0:
        s = sorted(latency)
        mean_ms = sum(latency) / len(latency)
        rank = min(math.ceil(0.95 * len(latency)), len(latency))
        p95 = s[rank - 1]
        lat_summary = {
            "mean": round(mean_ms, 4),
            "p95": round(p95, 4),
            "min": round(min(latency), 4),
            "max": round(max(latency), 4),
            "n": len(latency),
        }

    return {
        "n": n,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_precision": round(macro_precision, 4),
        "per_class_precision": {lab: round(precision[lab], 4) for lab in labels},
        "per_class_recall": {lab: round(recall[lab], 4) for lab in labels},
        "confusion_matrix": {"labels": labels, "matrix": cm},
        "always_yes_base_rate": round(base_rate, 4),
        "always_yes_accuracy": round(base_rate, 4),
        "latency_ms_per_row": lat_summary,
    }


def main():
    ap = argparse.ArgumentParser(description="T11 evaluation harness")
    ap.add_argument("input", nargs="?")
    ap.add_argument("--input", "-i", dest="input2")
    ap.add_argument("--out", "-o", default=None)
    args = ap.parse_args()
    inp = args.input or args.input2
    if not inp:
        print("usage: eval_harness.py INPUT.json [--out OUT.json]", file=sys.stderr)
        sys.exit(2)

    with open(inp) as f:
        data = json.load(f)

    labels = data.get("labels", DEFAULT_LABELS)
    gold = data["gold"]
    pred = data["pred"]
    latency = data.get("latency_ms")

    metrics = compute(gold, pred, labels, latency)
    result = {
        "run": data.get("run"),
        "split": data.get("split"),
        "labels": labels,
        "metrics": metrics,
    }
    if data.get("latency_summary") is not None and metrics["latency_ms_per_row"] is None:
        result["latency_summary_saved"] = data["latency_summary"]

    text = json.dumps(result, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text)
    print(text)


if __name__ == "__main__":
    main()
