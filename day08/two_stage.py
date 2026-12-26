"""Track 11 Day 8 - two-stage path: picker sentence first, then the label.

Stage 1 (no model): pick one verbatim sentence from the given abstract with the
Day 6 overlap scorer (clean tie-break, no gold answer used).

Stage 2 (label): three ways to decide yes / no / maybe on the same 100 val rows
  - tuned model: argmax over the three label token logits of the Day 8
    balanced label-only adapter (scores come from eval_tuned.json)
  - rule: a small cue rule over the picked sentence only
  - rule + tuned model: the rule adds a bonus to its label logit, then argmax
The model scores are read from the eval JSON written by train_label_balanced.py
--mode eval, so this script needs no model load and no GPU.

Usage:
  python t11/day08/two_stage.py
  python t11/day08/two_stage.py --adapter-tag tuned --bonus 8.0
"""
import argparse
import json
import re

VAL = "t11/day01/val.jsonl"
OUT_DIR = "t11/day08"
LABELS = ["yes", "no", "maybe"]
STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "was", "were", "is",
        "are", "we", "this", "that", "with", "for", "on", "by", "as", "at",
        "from", "be", "been", "it", "its", "these", "those", "has", "have",
        "had", "not", "no", "yes", "maybe", "than", "which", "their", "our",
        "does", "do", "did", "can", "could", "may", "might", "there", "what",
        "how", "who", "when", "why", "into", "also", "but", "if", "any"}

MAYBE_CUES = ["may ", "might ", "could ", "possibly", "unclear", "uncertain",
              "not clear", "inconclusive", "not known", "remains to be",
              "need for further", "further studies", "further research"]
NO_CUES = ["did not", "does not", "do not", "was not", "were not", "is not",
           "are not", "no significant", "no association", "not associated",
           "no evidence", "no difference", "no effect", "no benefit",
           "no increase", "no relationship", "no correlation", "failed to",
           "fail to", "cannot", "can not", "could not", "not support",
           "without", "neither", "no improvement", "not improve", "no impact",
           "not predictive", "no correlation", "no influence", "no better"]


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
        return 0.0
    l = lcs(h, r)
    p = l / len(h)
    rc = l / len(r)
    return 0.0 if p + rc == 0 else round(2 * p * rc / (p + rc), 4)


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    return [p.strip() for p in parts if len(words(p)) >= 5]


def load_val():
    rows = []
    with open(VAL) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)["messages"]
            user = msgs[1]["content"]
            answer = msgs[2]["content"].strip()
            abstract = user.split("\n\nQuestion:")[0]
            if abstract.startswith("Abstracts:"):
                abstract = abstract[len("Abstracts:"):]
            tail = user.split("\n\nQuestion:")
            question = tail[1].split("\nAnswer:")[0].strip() if len(tail) > 1 else ""
            label, _, sent = answer.partition(" ")
            rows.append({"user": user, "question": question.strip(), "abstract": abstract.strip(),
                         "gold_label": label.strip().lower(), "gold_sent": sent.strip(),
                         "sents": split_sentences(abstract)})
    return rows


def pick_sentence(row):
    """Overlap scorer from Day 6, clean tie-break: first sentence on a tie."""
    qc = set(content(row["question"]))
    best, best_score = "", -1.0
    for s in row["sents"]:
        score = len(qc & set(content(s))) / max(1, len(qc))
        if score > best_score:
            best, best_score = s, score
    if not best and row["sents"]:
        best = row["sents"][0]
    return best


def rule_label(sentence):
    low = " " + " ".join(words(sentence)) + " "
    for cue in MAYBE_CUES:
        if cue in low:
            return "maybe"
    for cue in NO_CUES:
        if cue in low:
            return "no"
    return "yes"


def metrics(preds, golds, tag):
    n = len(golds)
    acc = sum(p == g for p, g in zip(preds, golds)) / n
    conf = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(golds, preds):
        conf[g][p] += 1
    rec = {}
    for g in LABELS:
        tot = sum(conf[g].values())
        rec[g] = round(conf[g][g] / tot, 4) if tot else None
    present = [v for v in rec.values() if v is not None]
    gold_counts = {g: sum(conf[g].values()) for g in LABELS}
    return {"tag": tag, "n": n, "accuracy": round(acc, 4),
            "macro_recall": round(sum(present) / len(present), 4),
            "per_class_recall": rec, "gold_counts": gold_counts,
            "pred_counts": {p: preds.count(p) for p in LABELS},
            "val_always_yes_accuracy": round(max(gold_counts.values()) / n, 4),
            "confusion": conf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-tag", default="tuned")
    ap.add_argument("--bonus", type=float, default=8.0)
    args = ap.parse_args()

    rows = load_val()
    tuned = json.load(open(OUT_DIR + "/eval_{}.json".format(args.adapter_tag)))
    model_rows = tuned["rows"]
    if len(model_rows) != len(rows):
        raise SystemExit("eval rows %d != val rows %d" % (len(model_rows), len(rows)))
    golds = [r["gold_label"] for r in rows]

    pick_scores = []
    rule_preds, tuned_preds, combo_preds = [], [], []
    records = []
    for i, row in enumerate(rows):
        sent = pick_sentence(row)
        rl = rule_label(sent)
        scores = dict(model_rows[i]["scores"])
        tp = max(LABELS, key=lambda k: scores[k])
        boosted = dict(scores)
        boosted[rl] = boosted.get(rl, 0.0) + args.bonus
        cp = max(LABELS, key=lambda k: boosted[k])
        rule_preds.append(rl)
        tuned_preds.append(tp)
        combo_preds.append(cp)
        pick_scores.append(rouge_l(sent, row["gold_sent"]))
        records.append({"idx": i, "gold_label": row["gold_label"], "gold_sent": row["gold_sent"],
                        "picked_sent": sent, "picker_rouge_l_f": pick_scores[-1],
                        "model_scores": scores, "tuned_pred": tp, "rule_pred": rl,
                        "combo_pred": cp})

    # bonus sweep kept as information; the declared combo uses --bonus
    sweep = {}
    for b in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
        preds = []
        for i, rec in enumerate(records):
            sc = dict(rec["model_scores"])
            sc[rec["rule_pred"]] = sc.get(rec["rule_pred"], 0.0) + b
            preds.append(max(LABELS, key=lambda k: sc[k]))
        m = metrics(preds, golds, "bonus_{}".format(b))
        sweep[str(b)] = {"accuracy": m["accuracy"], "macro_recall": m["macro_recall"]}

    summary = {
        "n": len(rows),
        "picker": {"scorer": "overlap_only_clean_tie", "mean_rouge_l_f":
                   round(sum(pick_scores) / len(pick_scores), 4),
                   "grounded": len(rows)},
        "label": {
            "tuned_only": metrics(tuned_preds, golds, "tuned_only"),
            "rule_only": metrics(rule_preds, golds, "rule_only"),
            "rule_plus_tuned_bonus_{}".format(args.bonus): metrics(combo_preds, golds,
                                                                  "rule_plus_tuned_bonus_{}".format(args.bonus)),
        },
        "bonus_sweep_tuned_on_val": sweep,
        "note": ("Two-stage path: stage 1 is the extractive overlap picker (no model); "
                 "stage 2 combines the Day 8 balanced adapter logits with a cue rule over the "
                 "picked sentence. The bonus 8.0 is fixed before look at the val score; the "
                 "sweep is shown for reference and is tuned on val."),
    }
    json.dump({"summary": summary, "records": records}, open(OUT_DIR + "/two_stage.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
