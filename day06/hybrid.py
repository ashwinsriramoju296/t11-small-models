"""Track 11 Day 6, part 3 - the two-stage pipeline, end to end.

Day 6 measured the two halves separately:
  - extractive sentence pick, no model: ROUGE-L F1 0.245 (0.2378 with clean ties)
  - forced label token, tuned 135M model: macro recall 0.369, accuracy 0.30
    (majority baseline 0.56), so the label is still not learned

This script joins them into one pipeline and checks the whole answer string:
  answer = <label token> + one verbatim sentence from the given abstract

It is a real end-to-end measurement on the same 100 validation rows:
  - format valid: label in {yes,no,maybe} and a non-empty sentence, 100 rows
  - ROUGE-L F1 of the sentence against the gold citing sentence
  - grounding: share of content words in the sentence that come from the
    abstract (must be 1.0, because the sentence is copied)
  - label accuracy and macro recall of the pipeline as a whole

It also sweeps three sentence scorers so the choice is measured, not assumed.
The sweep is scored on the same validation split, so treat the winning weight
as a tuned estimate and not as a held-out number.

Usage:
  python t11/day06/hybrid.py
"""
import json
import math
import re

FORCED = "t11/day06/forced_label.json"
EXTRACT = "t11/day06/extract_pick.json"
VAL = "t11/day03/val_full.jsonl"
OUT = "t11/day06/hybrid.json"
STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "was", "were", "is",
        "are", "we", "this", "that", "with", "for", "on", "by", "as", "at",
        "from", "be", "been", "it", "its", "these", "those", "has", "have",
        "had", "not", "no", "yes", "maybe", "than", "which", "their", "our",
        "does", "do", "did", "can", "could", "may", "might", "there", "what",
        "how", "who", "when", "why", "into", "also", "but", "if", "any"}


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
            msgs = json.loads(line)
            user = msgs[1]["content"]
            answer = msgs[2]["content"].strip()
            abstract = user.split("\n\nQuestion:")[0]
            if abstract.startswith("Abstracts:"):
                abstract = abstract[len("Abstracts:"):]
            tail = user.split("\n\nQuestion:")
            question = tail[1].split("\nAnswer:")[0].strip() if len(tail) > 1 else ""
            label, _, sent = answer.partition(" ")
            rows.append({"question": question, "abstract": abstract,
                         "gold_label": label.strip().lower(), "gold_sent": sent.strip(),
                         "sents": split_sentences(abstract)})
    return rows


def main():
    rows = load_val()
    forced = json.load(open(FORCED))["tuned"]
    forced_preds = [p["pred"] for p in forced["preds"]]
    if len(forced_preds) != len(rows):
        raise SystemExit("forced label rows %d != val rows %d" % (len(forced_preds), len(rows)))

    # idf over the validation abstracts, same as extract_pick.py
    df, n = {}, len(rows)
    for row in rows:
        for w in set(w for s in row["sents"] for w in content(s)):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}

    def vec(text):
        tf = {}
        for w in content(text):
            tf[w] = tf.get(w, 0) + 1
        v = {w: (1 + math.log(c)) * idf.get(w, 1.0) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def pick(row, weight):
        qc = set(content(row["question"]))
        qv = vec(row["question"])
        best, best_score = "", -1.0
        for s in row["sents"]:
            sv = vec(s)
            cos = sum(x * sv.get(w, 0.0) for w, x in qv.items())
            ov = len(qc & set(content(s))) / max(1, len(qc))
            score = weight * cos + (1 - weight) * ov
            if score > best_score:
                best, best_score = s, score
        return best

    variants = {"cosine_only": 1.0, "overlap_only": 0.0, "mix_0.5": 0.5, "mix_0.3": 0.3}
    results = {}
    for name, weight in variants.items():
        scores, valid, grounded = [], 0, 0
        pred_labels = []
        for i, row in enumerate(rows):
            sent = pick(row, weight)
            pred_label = forced_preds[i]
            pred_labels.append(pred_label)
            answer = (pred_label + " " + sent).strip()
            head = answer.split()[0].lower().strip(".,:")
            ok = head in {"yes", "no", "maybe"} and len(words(sent)) >= 5
            valid += 1 if ok else 0
            ctx = set(content(row["abstract"]))
            sc = content(sent)
            grounded += 1 if sc and all(w in ctx for w in sc) else 0
            scores.append(rouge_l(sent, row["gold_sent"]))
        cnt = len(scores)
        correct = sum(1 for i, r in enumerate(rows) if pred_labels[i] == r["gold_label"])
        rec = {}
        for g in ("yes", "no", "maybe"):
            tot = sum(1 for r in rows if r["gold_label"] == g)
            hit = sum(1 for i, r in enumerate(rows) if r["gold_label"] == g and pred_labels[i] == g)
            rec[g] = round(hit / tot, 4) if tot else None
        results[name] = {
            "weight_cosine": weight,
            "mean_rouge_l_f": round(sum(scores) / cnt, 4),
            "format_valid": valid,
            "grounded": grounded,
            "label_accuracy": round(correct / len(rows), 4),
            "label_macro_recall": round(sum(v for v in rec.values() if v is not None) / 3, 4),
            "per_class_recall": rec,
        }

    best_name = max(results, key=lambda k: results[k]["mean_rouge_l_f"])
    summary = {
        "n": len(rows),
        "variants": results,
        "best_variant": best_name,
        "best_mean_rouge_l_f": results[best_name]["mean_rouge_l_f"],
        "compare": {"base_free_generation": 0.1068, "tuned_free_generation": 0.1836,
                    "extractive_overlap_only_day06_leaky_tie": 0.245, "oracle_sentence": 0.3183,
                    "always_yes_label_accuracy": 0.56},
        "note": ("Sentence ROUGE-L only. Label accuracy is the forced-label number, "
                 "carried through unchanged. Grounded and format_valid are counts out of n."),
    }
    samples = []
    for i, row in enumerate(rows[:8]):
        sent = pick(row, variants[best_name])
        samples.append({"gold_label": row["gold_label"], "pred_label": forced_preds[i],
                        "gold_sent": row["gold_sent"], "answer": forced_preds[i] + " " + sent,
                        "rouge_l_f": rouge_l(sent, row["gold_sent"])})
    json.dump({"summary": summary, "samples": samples}, open(OUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
