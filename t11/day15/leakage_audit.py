#!/usr/bin/env python3
"""T11 D15 leakage audit on PubMedQA ori_pqal.json (1000 records).

Checks: exact duplicate questions, near-duplicates, and overlap between
train / cal / test / val splits produced by the same split used in day14
and day16 (random.Random(20261223) then random.Random(20261228) stratified).

Usage: python leakage_audit.py [--out leakage_audit.json]
"""
import os, sys
if os.environ.get("PYTHONHASHSEED") != "42":
    os.environ["PYTHONHASHSEED"] = "42"
    os.execv(sys.executable, [sys.executable] + sys.argv)
import argparse
import difflib
import json
import math
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABELS = ["yes", "no", "maybe"]


def parse(path):
    data = json.load(open(path, encoding="utf-8"))
    rows = []
    for _, r in data.items():
        q = (r.get("QUESTION") or "").strip()
        ctx = " ".join(r.get("CONTEXTS") or []).strip()
        lab = (r.get("final_decision") or "").strip().lower()
        longa = re.split(r"(?<=[.!?])\s+", (r.get("LONG_ANSWER") or "").strip())[0]
        if not q or not ctx or lab not in set(LABELS) or not longa:
            continue
        if len(ctx) > 4200:
            ctx = ctx[-4200:]
        rows.append({"q": q, "ab": ctx, "label": lab, "sent": longa})
    return rows


def split(rows):
    r = random.Random(20261223)
    rows = list(rows)
    r.shuffle(rows)
    cut = int(len(rows) * 0.9)
    tr, va = rows[:cut], rows[cut:]
    rr = random.Random(20261228)
    by = {}
    for i, x in enumerate(tr):
        by.setdefault(x["label"], []).append(i)
    ci = []
    ti = []
    for lab, ids in by.items():
        rr.shuffle(ids)
        n = len(ids)
        c = max(1, int(n * 0.111))
        t = max(1, int(n * 0.111))
        ci += ids[:c]
        ti += ids[c:c + t]
    si = set(ci + ti)
    train = [tr[i] for i in range(len(tr)) if i not in si]
    cal = [tr[i] for i in ci]
    test = [tr[i] for i in ti]
    return train, cal, va, test


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", (s or "").lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", "-o", default="leakage_audit.json")
    args = ap.parse_args()

    pqal = os.path.join(ROOT, "t11", "day01", "ori_pqal.json")
    rows = parse(pqal)
    train, cal, va, test = split(rows)

    # build question lists per split
    splits = {
        "train": [r["q"] for r in train],
        "cal": [r["q"] for r in cal],
        "test": [r["q"] for r in test],
        "val": [r["q"] for r in va],
    }
    split_rows = {"train": train, "cal": cal, "test": test, "val": va}

    # normalized
    normed = {name: [norm(q) for q in qs] for name, qs in splits.items()}

    # exact duplicates within whole dataset
    from collections import Counter
    all_norm = [norm(r["q"]) for r in rows]
    c = Counter(all_norm)
    dup_groups = {q: n for q, n in c.items() if n > 1}
    exact_dup_extra = sum(n - 1 for n in dup_groups.values())

    # near-duplicates: pairs with similarity >= 0.9 (difflib) among distinct questions
    distinct_qs = list(set(all_norm))
    near_pairs = 0
    near_examples = []
    # cheap token-jaccard prefilter, then seqmatcher
    toks_list = [set(q.split()) for q in distinct_qs]
    for i in range(len(distinct_qs)):
        for j in range(i + 1, len(distinct_qs)):
            a, b = distinct_qs[i], distinct_qs[j]
            if a == b:
                continue
            ta, tb = toks_list[i], toks_list[j]
            if not ta or not tb:
                continue
            jac = len(ta & tb) / len(ta | tb)
            if jac < 0.8:
                continue
            ratio = difflib.SequenceMatcher(None, a, b).ratio()
            if ratio >= 0.9:
                near_pairs += 1
                if len(near_examples) < 10:
                    near_examples.append({"q1": a[:80], "q2": b[:80], "ratio": round(ratio, 3)})
    # token jaccard near-dup (>=0.9) as a second signal
    def toks(s):
        return set(s.split())
    jac_pairs = 0
    for i in range(len(distinct_qs)):
        for j in range(i + 1, len(distinct_qs)):
            a, b = distinct_qs[i], distinct_qs[j]
            if a == b:
                continue
            ta, tb = toks(a), toks(b)
            if not ta or not tb:
                continue
            jac = len(ta & tb) / len(ta | tb)
            if jac >= 0.9:
                jac_pairs += 1

    # overlap between splits (exact normalized question)
    def overlap(a, b):
        sa, sb = set(normed[a]), set(normed[b])
        return len(sa & sb), sorted(list(sa & sb))[:5]

    pairs = ["train", "cal", "test", "val"]
    overlap_counts = {}
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            a, b = pairs[i], pairs[j]
            cnt, ex = overlap(a, b)
            overlap_counts["%s_vs_%s" % (a, b)] = {"count": cnt, "examples": ex}

    # near-overlap between splits: questions in one split that are near-dups of questions in another
    def near_overlap(a, b):
        count = 0
        seen = set()
        for qa in normed[a]:
            for qb in normed[b]:
                if qa == qb:
                    continue
                if difflib.SequenceMatcher(None, qa, qb).ratio() >= 0.9:
                    count += 1
                    break
        return count

    near_overlap_counts = {}
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            a, b = pairs[i], pairs[j]
            near_overlap_counts["%s_vs_%s" % (a, b)] = near_overlap(a, b)

    # label distribution per split
    label_dist = {}
    for name, rs in split_rows.items():
        from collections import Counter
        label_dist[name] = dict(Counter(r["label"] for r in rs))

    result = {
        "dataset": "PubMedQA ori_pqal.json",
        "source": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
        "licence": "MIT",
        "total_records_parsed": len(rows),
        "raw_records_in_file": len(json.load(open(pqal))),
        "split_sizes": {name: len(rs) for name, rs in split_rows.items()},
        "label_distribution": label_dist,
        "exact_duplicate_questions": {
            "distinct_questions": len(set(all_norm)),
            "extra_duplicate_rows": exact_dup_extra,
            "duplicate_groups": len(dup_groups),
        },
        "near_duplicates": {
            "distinct_questions": len(distinct_qs),
            "pairs_seqmatcher_ge_0.9": near_pairs,
            "pairs_token_jaccard_ge_0.9": jac_pairs,
            "examples": near_examples,
        },
        "split_overlap_exact": overlap_counts,
        "split_overlap_near": near_overlap_counts,
        "inflation_note": "If test questions also appear in train/cal, the model can memorise them and inflate macro recall. Counts above are the exact overlaps found.",
    }

    text = json.dumps(result, indent=2)
    out_path = args.out
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
