"""Track 11 Day 10 - honest held-out calibration of the day 9 label decision.

Fits the threshold calibration on fold A only, measures raw and calibrated
accuracy + macro recall on fold B only. Never tunes on fold B.
Usage (from runroot, i.e. parent of t11/):
  python t11/day10/calibrate_heldout.py
Inputs: t11/day09/eval_tuned.json (per-row tuned logits from day 9 eval).
Outputs: t11/day10/results_heldout.json
"""
import json, random, os

LABELS = ["yes", "no", "maybe"]
SEED_SPLIT = 20261228
GRID = [round(x * 0.5, 2) for x in range(-16, 17)]

def load_rows(path):
    d = json.load(open(path))
    return d["rows"], d.get("gold_counts", {})

def metrics(preds, golds):
    n = len(golds)
    acc = sum(p == g for p, g in zip(preds, golds)) / n
    conf = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(golds, preds):
        conf[g][p] += 1
    rec = {}
    for g in LABELS:
        tot = sum(conf[g].values())
        rec[g] = round(conf[g][g] / tot, 4) if tot else 0.0
    macro = round(sum(rec.values()) / len(rec), 4)
    return {"n": n, "accuracy": round(acc, 4), "macro_recall": macro,
            "per_class_recall": rec, "pred_counts": {p: preds.count(p) for p in LABELS},
            "confusion": conf}

def split_indices(rows, seed, frac=0.5):
    rng = random.Random(seed)
    cal, test = [], []
    for lab in LABELS:
        idx = [i for i, r in enumerate(rows) if r["gold"] == lab]
        rng.shuffle(idx)
        cut = int(len(idx) * frac)
        cal.extend(idx[:cut]); test.extend(idx[cut:])
    return sorted(cal), sorted(test)

def raw_preds(rows_subset):
    return [max(LABELS, key=lambda k: r["scores"][k]) for r in rows_subset]

def calibrate_on(fold_rows):
    # threshold sweep over biases for no and maybe (yes ref 0)
    golds = [r["gold"] for r in fold_rows]
    best = None
    for bn in GRID:
        for bm in GRID:
            preds = []
            for r in fold_rows:
                adj = {"yes": r["scores"]["yes"], "no": r["scores"]["no"] + bn,
                       "maybe": r["scores"]["maybe"] + bm}
                preds.append(max(LABELS, key=lambda k: adj[k]))
            m = metrics(preds, golds)
            key = (m["accuracy"], m["macro_recall"])
            if best is None or key > best[0]:
                best = (key, bn, bm, m, preds)
    (_, bn, bm, mfit, _) = best
    return bn, bm, mfit

def apply_cal(rows_subset, bn, bm):
    golds = [r["gold"] for r in rows_subset]
    preds = []
    for r in rows_subset:
        adj = {"yes": r["scores"]["yes"], "no": r["scores"]["no"] + bn,
               "maybe": r["scores"]["maybe"] + bm}
        preds.append(max(LABELS, key=lambda k: adj[k]))
    return preds, golds

def main():
    rows, _ = load_rows("t11/day09/eval_tuned.json")
    cal_idx, test_idx = split_indices(rows, SEED_SPLIT, 0.5)
    cal_rows = [rows[i] for i in cal_idx]
    test_rows = [rows[i] for i in test_idx]
    bn, bm, mfit = calibrate_on(cal_rows)
    # fold A raw
    cal_raw_preds = raw_preds(cal_rows)
    cal_raw_m = metrics(cal_raw_preds, [r["gold"] for r in cal_rows])
    # fold B raw
    test_raw_preds = raw_preds(test_rows)
    test_raw_m = metrics(test_raw_preds, [r["gold"] for r in test_rows])
    # fold B calibrated
    test_cal_preds, test_golds = apply_cal(test_rows, bn, bm)
    test_cal_m = metrics(test_cal_preds, test_golds)
    # fold B always-yes
    ay_preds = ["yes"] * len(test_rows)
    test_ay_m = metrics(ay_preds, test_golds)
    # fold A calibrated (in-sample, for reference)
    cal_cal_preds, cal_golds = apply_cal(cal_rows, bn, bm)
    cal_cal_m = metrics(cal_cal_preds, cal_golds)

    result = {
        "day": 10, "date": "2026-12-28",
        "source": "t11/day09/eval_tuned.json (tuned adapter ckpt_24 logits)",
        "n_val": len(rows),
        "split": {"seed": SEED_SPLIT, "frac_cal": 0.5,
                  "n_cal": len(cal_rows), "n_test": len(test_rows),
                  "cal_gold_counts": {g: sum(r["gold"] == g for r in cal_rows) for g in LABELS},
                  "test_gold_counts": {g: sum(r["gold"] == g for r in test_rows) for g in LABELS}},
        "calibration": {"method": "threshold_sweep", "fit_on": "fold_A_only",
                        "bias_no": bn, "bias_maybe": bm, "grid_step": 0.5,
                        "never_tuned_on_fold_B": True},
        "fold_A_cal (in-sample fit)": {"raw_argmax": cal_raw_m, "calibrated": cal_cal_m},
        "fold_B_heldout (test)": {"raw_argmax": test_raw_m, "calibrated": test_cal_m,
                                  "always_yes_baseline": test_ay_m},
        "reference": {"day9_insample_calibrated": {"accuracy": 0.59, "macro_recall": 0.402},
                      "always_yes_full_val": {"accuracy": 0.56, "macro_recall": 0.333}},
    }
    os.makedirs("t11/day10", exist_ok=True)
    out = "t11/day10/results_heldout.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ("n_val", "split", "calibration")}, indent=1))
    print("fold_A raw", cal_raw_m["accuracy"], cal_raw_m["macro_recall"])
    print("fold_A cal", cal_cal_m["accuracy"], cal_cal_m["macro_recall"])
    print("fold_B raw", test_raw_m["accuracy"], test_raw_m["macro_recall"])
    print("fold_B cal", test_cal_m["accuracy"], test_cal_m["macro_recall"])
    print("fold_B always-yes", test_ay_m["accuracy"], test_ay_m["macro_recall"])
    print("wrote", out)

if __name__ == "__main__":
    main()
