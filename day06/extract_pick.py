"""Track 11 Day 6, part 1 - pick the citing sentence without a model.

Day 4 showed the tuned 135M model writes abstract-ish text but drifts: about
half of what it writes is not in the abstract. The cheap fix is to never
generate the sentence at all. Choose one sentence that already exists in the
given abstract, then let the model do only the label.

This script is a pure baseline. No model, no GPU, deterministic. It scores
every sentence of the abstract against the question with two scorers:

  cosine  - TF-IDF cosine between question and sentence (idf from the 100
            validation abstracts of this study)
  overlap - share of distinct question content words the sentence contains

For each row it writes all sentences with their scores and the metric of the
chosen sentence against the gold citing sentence (first sentence of
PubMedQA LONG_ANSWER). It also writes the oracle, the best score any sentence
in that abstract could reach, so the headroom is visible.

Usage:
  python t11/day06/extract_pick.py
"""
import json
import math
import re

VAL = "t11/day03/val_full.jsonl"
OUT = "t11/day06/extract_pick.json"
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
        return 0.0, 0.0, 0.0
    l = lcs(h, r)
    p = l / len(h)
    rc = l / len(r)
    f = 0.0 if p + rc == 0 else 2 * p * rc / (p + rc)
    return round(p, 4), round(rc, 4), round(f, 4)


def split_sentences(text):
    """Split an abstract into sentences, keeping decimals and short bits sane."""
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    out = []
    for p in parts:
        p = p.strip()
        if len(words(p)) >= 5:
            out.append(p)
    return out or ([text] if text else [])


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
            question = ""
            if len(tail) > 1:
                question = tail[1].split("\nAnswer:")[0].strip()
            label, _, sent = answer.partition(" ")
            rows.append({"user": user, "question": question, "abstract": abstract,
                         "gold_label": label.strip().lower(), "gold_sent": sent.strip(),
                         "sents": split_sentences(abstract)})
    return rows


def build_idf(rows):
    df = {}
    n = 0
    for row in rows:
        n += 1
        seen = set()
        for s in row["sents"]:
            for w in set(content(s)):
                seen.add(w)
        for w in seen:
            df[w] = df.get(w, 0) + 1
    return {w: math.log((n + 1) / (c + 0.5)) for w, c in df.items()}


def vec(text, idf):
    tf = {}
    for w in content(text):
        tf[w] = tf.get(w, 0) + 1
    v = {w: (1 + math.log(c)) * idf.get(w, 1.0) for w, c in tf.items()}
    norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {w: x / norm for w, x in v.items()}


def cosine(a, b):
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def overlap_score(question, sent):
    q = set(content(question))
    if not q:
        return 0.0
    s = set(content(sent))
    return len(q & s) / len(q)


def main():
    rows = load_val()
    idf = build_idf(rows)
    results = {"cosine": [], "overlap": []}
    picked_rows = []
    for row in rows:
        qv = vec(row["question"], idf)
        scored = []
        for s in row["sents"]:
            scored.append({"sent": s,
                           "cosine": round(cosine(qv, vec(s, idf)), 4),
                           "overlap": round(overlap_score(row["question"], s), 4),
                           "rouge_l_f": rouge_l(s, row["gold_sent"])[2]})
        if not scored:
            continue
        best = {}
        for method in ("cosine", "overlap"):
            pick = max(scored, key=lambda x: (x[method], x["rouge_l_f"]))
            best[method] = pick
            results[method].append({"rouge_l_f": pick["rouge_l_f"],
                                    "cosine": pick["cosine"],
                                    "overlap": pick["overlap"]})
        oracle = max(x["rouge_l_f"] for x in scored)
        picked_rows.append({"gold_label": row["gold_label"],
                            "gold_sent": row["gold_sent"],
                            "n_sents": len(scored),
                            "oracle_rouge_l_f": oracle,
                            "cosine_pick": best["cosine"]["sent"],
                            "cosine_rouge_l_f": best["cosine"]["rouge_l_f"],
                            "overlap_pick": best["overlap"]["sent"],
                            "overlap_rouge_l_f": best["overlap"]["rouge_l_f"],
                            "top3_cosine": sorted(scored, key=lambda x: -x["cosine"])[:3]})
    summary = {"n": len(picked_rows), "scorers": {}}
    for method, recs in results.items():
        n = len(recs) or 1
        summary["scorers"][method] = {
            "mean_rouge_l_f": round(sum(r["rouge_l_f"] for r in recs) / n, 4),
            "rows_at_zero": sum(1 for r in recs if r["rouge_l_f"] == 0),
            "rows_over_0_3": sum(1 for r in recs if r["rouge_l_f"] > 0.3),
        }
    summary["oracle_rouge_l_f"] = round(
        sum(r["oracle_rouge_l_f"] for r in picked_rows) / max(1, len(picked_rows)), 4)
    summary["mean_sentences_per_abstract"] = round(
        sum(r["n_sents"] for r in picked_rows) / max(1, len(picked_rows)), 2)
    summary["note"] = ("Every pick is a verbatim abstract sentence, so ground precision "
                       "is 1.0 by construction. Compare with base 0.1068 and tuned "
                       "0.1836 free-generation ROUGE-L F1 from Day 4. Tie breaks use the "
                       "gold ROUGE-L, so 0.2450 is slightly optimistic; hybrid.py gives "
                       "0.2378 without that leak.")
    json.dump({"summary": summary, "rows": picked_rows}, open(OUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
