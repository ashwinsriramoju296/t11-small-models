"""Build a fine-tuning dataset from PubMedQA (github.com/pubmedqa/pubmedqa).

Source: PubMedQA ori_pqal.json, 1000 questions, each with contexts, a long
answer and a final yes/no/maybe label.
Output: train.jsonl and val.jsonl in chat format, one example per line.
No GPU is needed to run this script.
"""
import json
import random
import sys

SRC = "ori_pqal.json"
SYSTEM = (
    "You answer biomedical questions from the given abstracts. "
    "Use only the abstracts. Answer with one word first: yes, no or maybe. "
    "Then give one sentence that cites the abstract."
)


def build(record):
    question = record["QUESTION"].strip()
    contexts = record.get("CONTEXTS") or []
    context = " ".join(contexts).strip()
    label = record["final_decision"].strip().lower()
    long_answer = record.get("LONG_ANSWER", "").strip()
    if not question or not context or label not in {"yes", "no", "maybe"}:
        return None
    user = "Abstracts:\n{}\n\nQuestion: {}\nAnswer:".format(context, question)
    assistant = label
    if long_answer:
        assistant = "{} {}".format(label, long_answer)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def main():
    data = json.load(open(SRC, encoding="utf-8"))
    rows = []
    for _, record in data.items():
        example = build(record)
        if example:
            rows.append(example)
    random.Random(20261221).shuffle(rows)
    cut = int(len(rows) * 0.9)
    train, val = rows[:cut], rows[cut:]
    with open("train.jsonl", "w", encoding="utf-8") as handle:
        for row in train:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open("val.jsonl", "w", encoding="utf-8") as handle:
        for row in val:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    chars = sum(len(row["messages"][1]["content"]) for row in rows)
    labels = {}
    for row in rows:
        first = row["messages"][2]["content"].split()[0]
        labels[first] = labels.get(first, 0) + 1
    print("records in source:", len(data))
    print("examples kept:", len(rows))
    print("train:", len(train), "val:", len(val))
    print("mean user characters:", round(chars / len(rows), 1))
    print("label counts:", json.dumps(labels, sort_keys=True))
    print("first line of train.jsonl (first 200 chars):")
    print(open("train.jsonl", encoding="utf-8").readline()[:200])


if __name__ == "__main__":
    sys.exit(main())
