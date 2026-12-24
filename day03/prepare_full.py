"""Track 11 Day 3 - build full-answer SFT data from PubMedQA (allowed item 16).

Day 2 trained on the label token only and the model learned the class prior.
Day 3 trains on the whole answer (label + citing sentence), keeps the question
last, caps the sequence at 320 tokens, and feeds class-balanced batches.

Source: t11/day01/ori_pqal.json (PubMedQA, 1000 records).
Output: t11/day03/train_full.jsonl, val_full.jsonl (chat format, one per line)
        t11/day03/data_stats.json (real counts, no estimates)
"""
import json
import random
import re

SRC = "t11/day01/ori_pqal.json"
OUT_DIR = "t11/day03"
SYSTEM = (
    "You answer biomedical questions from the given abstracts. "
    "Use only the abstracts. Answer with one word first: yes, no or maybe. "
    "Then give one sentence that cites the abstract."
)
MAX_CHARS = 4200  # keeps the encoded prompt under the 320 token cap in most rows
SEED = 20261223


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
    # keep the tail of the context so the question stays last
    if len(context) > MAX_CHARS:
        context = context[-MAX_CHARS:]
    user = "Abstracts:\n{}\n\nQuestion: {}\nAnswer:".format(context, question)
    assistant = "{} {}".format(label, long_answer)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "label": label,
    }


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    rows, dropped = [], 0
    for _, record in data.items():
        ex = build(record)
        if ex is None:
            dropped += 1
            continue
        rows.append(ex)
    random.Random(SEED).shuffle(rows)
    cut = int(len(rows) * 0.9)
    train, val = rows[:cut], rows[cut:]

    # class-balanced order: repeat each class until every class has the same count
    by_label = {}
    for row in train:
        by_label.setdefault(row["label"], []).append(row)
    biggest = max(len(v) for v in by_label.values())
    balanced = []
    rng = random.Random(SEED)
    for label, items in by_label.items():
        pool = items[:]
        while len(pool) < biggest:
            rng.shuffle(items)
            pool.extend(items)
        balanced.extend(pool[:biggest])
    rng.shuffle(balanced)

    for name, part in (("train_full.jsonl", balanced), ("val_full.jsonl", val)):
        with open("{}/{}".format(OUT_DIR, name), "w", encoding="utf-8") as handle:
            for row in part:
                handle.write(json.dumps(row["messages"], ensure_ascii=False) + "\n")

    def counts(part):
        out = {}
        for row in part:
            out[row["label"]] = out.get(row["label"], 0) + 1
        return dict(sorted(out.items()))

    stats = {
        "source": SRC,
        "source_records": len(data),
        "kept": len(rows),
        "dropped_missing_field": dropped,
        "train_raw": len(train),
        "train_balanced": len(balanced),
        "val": len(val),
        "train_raw_labels": counts(train),
        "train_balanced_labels": counts(balanced),
        "val_labels": counts(val),
        "answer_chars_mean": round(sum(len(r["messages"][2]["content"]) for r in rows) / len(rows), 1),
        "user_chars_mean": round(sum(len(r["messages"][1]["content"]) for r in rows) / len(rows), 1),
        "seed": SEED,
        "notes": "answer = label + first sentence of LONG_ANSWER, question last, context tail capped at 4200 chars",
    }
    json.dump(stats, open("{}/data_stats.json".format(OUT_DIR), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
