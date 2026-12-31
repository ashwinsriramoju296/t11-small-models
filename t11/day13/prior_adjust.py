"""Track 11 Day 13 - prior (logit) adjustment + 2-fold cross-fit over the train split.

Adjustment: for the three class scores (logits for " yes"/" no"/" maybe")
produced by the served few-shot path, subtract alpha * log(train prior)
from each score, then take the argmax. alpha is chosen by 2-fold
cross-fitting inside the 900 raw train rows only (never on the 100 val rows).
"""
import json
import os
import sys
import time
import math
import random

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "t11", "day12"))
import serve  # noqa: E402

LABELS = ["yes", "no", "maybe"]
PRIORS = [0.552, 0.338, 0.110]  # train-split class priors, yes/no/maybe
LOG_PRIORS = [math.log(p) for p in PRIORS]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
SEED = 20261223
CACHE = os.path.join(ROOT, "scratchpad", "crossfit_cache.json")


def raw_train_rows():
    """Return the 900 raw (unbalanced) train rows as list of dicts."""
    import re
    src = os.path.join(ROOT, "t11", "day01", "ori_pqal.json")
    data = json.load(open(src, encoding="utf-8"))

    def first_sentence(text, limit=60):
        text = " ".join(text.split())
        if not text:
            return ""
        cut = re.split(r"(?<=[.!?])\s+", text)[0]
        words = cut.split()
        if len(words) > limit:
            cut = " ".join(words[:limit]) + "."
        return cut

    def build(record):
        question = (record.get("QUESTION") or "").strip()
        contexts = record.get("CONTEXTS") or []
        context = " ".join(contexts).strip()
        label = (record.get("final_decision") or "").strip().lower()
        long_answer = first_sentence(record.get("LONG_ANSWER") or "")
        if not question or not context or label not in {"yes", "no", "maybe"} or not long_answer:
            return None
        if len(context) > 4200:
            context = context[-4200:]
        user = "Abstracts:\n{}\n\nQuestion: {}\nAnswer:".format(context, question)
        return {"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": label + " " + long_answer},
        ], "label": label}

    rows = []
    for _, record in data.items():
        ex = build(record)
        if ex is None:
            continue
        rows.append(ex)
    random.Random(SEED).shuffle(rows)
    cut = int(len(rows) * 0.9)
    train = rows[:cut]
    out = []
    for r in train:
        msgs = r["messages"]
        abstract, question = serve.parse_prompt(msgs[1]["content"])
        out.append({"abstract": abstract, "question": question, "label": r["label"]})
    return out


def score_with_examples(abstract, question, examples):
    """Score one row using the given few-shot examples; return 3 floats."""
    old = serve.STATE.get("examples")
    serve.STATE["examples"] = examples
    serve.init_model()
    prompt = serve.build_fewshot_prompt(abstract, question)
    tok = serve.STATE["tok"]
    model = serve.STATE["model"]
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt", truncation=True,
              max_length=serve.MAX_LEN, truncation_side="left").input_ids
    with __import__("torch").no_grad():
        logits = model(input_ids=ids).logits[0, -1]
    scores = [float(logits[i]) for i in serve.STATE["label_ids"]]
    serve.STATE["examples"] = old if old is not None else serve.STATE["examples"]
    return scores


def build_examples_from_rows(rows):
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    exs = []
    for lab in LABELS:
        if by.get(lab):
            r = by[lab][0]
            exs.append({"abstract": r["abstract"], "question": r["question"], "label": lab})
    return exs


def adjust(scores, alpha):
    return [s - alpha * lp for s, lp in zip(scores, LOG_PRIORS)]


def predict(scores, alpha):
    adj = adjust(scores, alpha)
    return LABELS[max(range(3), key=lambda k: adj[k])]


def fold_metrics(rows_scored, alpha):
    """rows_scored: list of (gold_label, scores). Return acc, macro recall, per-class recall."""
    tp = {l: 0 for l in LABELS}
    fn = {l: 0 for l in LABELS}
    correct = 0
    n = 0
    for gold, scores in rows_scored:
        pred = predict(scores, alpha)
        n += 1
        if pred == gold:
            correct += 1
            tp[gold] += 1
        else:
            fn[gold] += 1
    recalls = {}
    for l in LABELS:
        denom = tp[l] + fn[l]
        recalls[l] = tp[l] / denom if denom else 0.0
    macro = sum(recalls.values()) / len(recalls)
    acc = correct / n if n else 0.0
    return {"accuracy": acc, "macro_recall": macro, "per_class_recall": recalls, "n": n}


def cross_fit():
    """Run 2-fold cross-fit on the 900 raw train rows. Cache and return results."""
    if os.path.exists(CACHE):
        try:
            with open(CACHE, encoding="utf-8") as f:
                cached = json.load(f)
            if "fold_scores" in cached and "chosen_alpha" in cached:
                return cached
        except Exception:
            pass

    rows = raw_train_rows()
    assert len(rows) == 900, len(rows)
    f0 = rows[:450]
    f1 = rows[450:]
    folds = [(f0, f1), (f1, f0)]  # (eval_fold, other_fold)

    # score each eval fold using examples from other fold
    scored_folds = []  # list of list of (gold, scores)
    for eval_fold, other_fold in folds:
        exs = build_examples_from_rows(other_fold)
        scored = []
        for r in eval_fold:
            sc = score_with_examples(r["abstract"], r["question"], exs)
            scored.append((r["label"], sc))
        scored_folds.append(scored)

    # sweep alpha
    results = {"alphas": ALPHAS, "folds": [], "per_alpha": {}}
    for i, scored in enumerate(scored_folds):
        results["folds"].append({"n": len(scored)})
    for alpha in ALPHAS:
        fold_ms = []
        for scored in scored_folds:
            m = fold_metrics(scored, alpha)
            fold_ms.append(m)
        # average
        avg_acc = sum(m["accuracy"] for m in fold_ms) / len(fold_ms)
        avg_macro = sum(m["macro_recall"] for m in fold_ms) / len(fold_ms)
        avg_recalls = {l: sum(m["per_class_recall"][l] for m in fold_ms) / len(fold_ms) for l in LABELS}
        results["per_alpha"][str(alpha)] = {
            "fold0": fold_ms[0],
            "fold1": fold_ms[1],
            "avg_accuracy": avg_acc,
            "avg_macro_recall": avg_macro,
            "avg_per_class_recall": avg_recalls,
        }

    # choose alpha by avg macro recall
    best_alpha = max(ALPHAS, key=lambda a: results["per_alpha"][str(a)]["avg_macro_recall"])
    results["chosen_alpha"] = best_alpha
    results["fold_scores"] = {str(a): results["per_alpha"][str(a)] for a in ALPHAS}

    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    t0 = time.time()
    res = cross_fit()
    print("chosen_alpha:", res["chosen_alpha"])
    for a in ALPHAS:
        p = res["per_alpha"][str(a)]
        print("alpha", a, "avg_acc", round(p["avg_accuracy"], 4), "avg_macro", round(p["avg_macro_recall"], 4),
              "recalls", {l: round(p["avg_per_class_recall"][l], 4) for l in LABELS})
    print("elapsed_sec:", round(time.time() - t0, 1))
