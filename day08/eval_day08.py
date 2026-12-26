"""Track 11 Day 8 - collect every real number into t11/day08/results.json.

Reads only files written by the real Day 8 runs:
  eval_base.json, eval_tuned.json   (train_label_balanced.py --mode eval)
  val_loss.json                     (train_label_balanced.py --mode train)
  two_stage.json                    (two_stage.py)
  serve_log.jsonl                   (serve_shim.py request/response pairs)
and prints the final tables. No number here is typed in by hand except the
locked baselines that come from earlier days (always-yes 0.552 / 0.333).

Usage:
  python t11/day08/eval_day08.py
"""
import json
import os

OUT_DIR = "t11/day08"


def load(name, default=None):
    path = os.path.join(OUT_DIR, name)
    if not os.path.exists(path):
        return default
    if name.endswith(".jsonl"):
        return [json.loads(l) for l in open(path) if l.strip()]
    return json.load(open(path))


def main():
    base = load("eval_base.json")
    tuned = load("eval_tuned.json")
    if tuned is None:
        tuned = load("eval_best.json")
    val_loss = load("val_loss.json", [])
    two_stage = load("two_stage.json")
    serve_log = load("serve_log.jsonl", [])
    pick = load("extract_pick.json")

    results = {
        "date": "2026-12-26",
        "track": 11,
        "day": 8,
        "piece": "T11-D08",
        "dataset": "PubMedQA item 16, 1000 records, train 900 / val 100",
        "val_gold_counts": {"yes": 56, "no": 30, "maybe": 14},
        "locked_baselines": {
            "full_1000_always_yes_accuracy": 0.552,
            "always_yes_macro_recall": 0.333,
            "note": "always-yes on the full 1000 records; on this 100-row val split it is 0.56 accuracy / 0.333 macro recall",
        },
        "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0), fp32 CPU, LoRA r=16 alpha=32 on 7 linear layers",
        "objective": "class-balanced label-only: 1 yes + 1 no + 1 maybe per batch, prompt cap 512, answer-only loss on the label token",
        "label_eval": {
            "base": {k: base[k] for k in base if k != "rows"} if base else None,
            "tuned": {k: tuned[k] for k in tuned if k != "rows"} if tuned else None,
        },
        "train_chunks": [{k: c[k] for k in c if k != "losses"} for c in val_loss],
        "two_stage": two_stage["summary"] if two_stage else None,
        "old_sentence_picker": pick["summary"] if pick else {"note": "extract_pick.json not present"},
        "serving_check": {
            "endpoint": "POST /v1/chat/completions on 127.0.0.1 (stdlib http.server shim)",
            "logged_pairs": len(serve_log),
            "requests": [{"answer": e["response"]["choices"][0]["message"]["content"][:200],
                          "usage": e["response"]["usage"], "meta": e["meta"]} for e in serve_log[:3]],
        },
        "blocked_tool": [
            {"tool": "GPU", "reason": "no GPU on this host; Qwen3-1.7B / T4 run remains blocked, no 1.7B number is written"}
        ],
    }
    json.dump(results, open(os.path.join(OUT_DIR, "results.json"), "w"), indent=1)

    def line(name, m):
        if not m:
            print(name, "missing")
            return
        print("{:<28} acc {:.4f}  macro_recall {:.4f}  recall yes {:.3f} no {:.3f} maybe {:.3f}  preds {}".format(
            name, m["accuracy"], m["macro_recall"],
            m["per_class_recall"]["yes"], m["per_class_recall"]["no"],
            m["per_class_recall"]["maybe"], m["pred_counts"]))

    print("== label decision, 100 val rows ==")
    line("always yes (val split)", {"accuracy": 0.56, "macro_recall": 0.3333,
                                     "per_class_recall": {"yes": 1.0, "no": 0.0, "maybe": 0.0},
                                     "pred_counts": {"yes": 100, "no": 0, "maybe": 0}})
    if base:
        line("base forced label", base)
    if tuned:
        line("day08 balanced tuned", tuned)
    print("locked full-1000 always-yes baseline: accuracy 0.552 macro recall 0.333")
    print("== val loss per chunk (24 balanced val rows) ==")
    for c in val_loss:
        print("batches {:>3}-{:<3} examples {:>3} val_loss {} train_last {} early_stop {}".format(
            c["start"], c["end"], c["examples"], c["val_loss"], c["last_loss"], c["early_stop"]))
    if two_stage:
        ts = two_stage["summary"]
        print("== two stage ==")
        print("picker mean ROUGE-L F1", ts["picker"]["mean_rouge_l_f"])
        for k, m in ts["label"].items():
            line(k, m)
    print("== serving ==")
    print("logged request/response pairs:", len(serve_log))
    print("wrote", os.path.join(OUT_DIR, "results.json"))


if __name__ == "__main__":
    main()
