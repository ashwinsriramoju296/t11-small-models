"""T11 D16: eval for the small neural classifier."""
import json, os, re, time, math, random, platform
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABELS = ["yes", "no", "maybe"]

def W(t): return re.findall(r"[a-z0-9]+", (t or "").lower())

def parse(path):
    data = json.load(open(path, encoding="utf-8")); rows = []
    for _, r in data.items():
        q = (r.get("QUESTION") or "").strip()
        ctx = " ".join(r.get("CONTEXTS") or []).strip()
        lab = (r.get("final_decision") or "").strip().lower()
        longa = re.split(r"(?<=[.!?])\s+", (r.get("LONG_ANSWER") or "").strip())[0]
        if not q or not ctx or lab not in set(LABELS) or not longa: continue
        if len(ctx) > 4200: ctx = ctx[-4200:]
        rows.append({"q": q, "ab": ctx, "label": lab, "sent": longa})
    return rows

def split(rows):
    r = random.Random(20261223); rows = list(rows); r.shuffle(rows)
    cut = int(len(rows) * .9); tr, va = rows[:cut], rows[cut:]
    rr = random.Random(20261228); by = {}
    for i, x in enumerate(tr): by.setdefault(x["label"], []).append(i)
    ci = []; ti = []
    for lab, ids in by.items():
        rr.shuffle(ids); n = len(ids); c = max(1, int(n * .111)); t = max(1, int(n * .111))
        ci += ids[:c]; ti += ids[c:c + t]
    si = set(ci + ti)
    train = [tr[i] for i in range(len(tr)) if i not in si]
    cal = [tr[i] for i in ci]; test = [tr[i] for i in ti]
    return train, cal, va, test

def encode(text, vocab, max_len):
    ids = [vocab.get(w, 1) for w in W(text)]
    if len(ids) > max_len: ids = ids[:max_len]
    mask = [1] * len(ids)
    if len(ids) < max_len:
        pad = max_len - len(ids)
        ids = ids + [0] * pad
        mask = mask + [0] * pad
    return ids, mask

class Net(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden, num_classes, pad_idx=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)
        self.drop = nn.Dropout(0.3)
    def forward(self, x, mask):
        e = self.emb(x)
        e = e * mask.unsqueeze(-1)
        pooled = e.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        h = torch.relu(self.fc1(pooled))
        h = self.drop(h)
        return self.fc2(h)

def band(P, tau):
    idx = P.argmax(1); mx = P.max(1).values
    return torch.where(mx < tau, torch.full_like(idx, 2), idx)

def metrics(pred, gold):
    n = len(gold); acc = sum(p == g for p, g in zip(pred, gold)) / n; rec = {}
    for li, l in enumerate(LABELS):
        tot = sum(1 for g in gold if g == li); hit = sum(1 for p, g in zip(pred, gold) if g == li and p == li)
        rec[l] = hit / tot if tot else 0.0
    return {"accuracy": round(acc, 4), "macro_recall": round(sum(rec.values()) / 3, 4),
            "per_class_recall": {l: round(rec[l], 4) for l in LABELS}}

def main():
    ckpt_path = os.path.join(ROOT, "t11", "day16", "model_day16.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    vocab = ckpt["vocab"]; cfg = ckpt["config"]; tau = ckpt["tau"]
    V = cfg["vocab_size"]; E = cfg["embed_dim"]; H = cfg["hidden"]; ML = cfg["max_len"]
    model = Net(V, E, H, 3)
    model.load_state_dict(ckpt["state_dict"]); model.eval()

    pqal = os.path.join(ROOT, "t11", "day01", "ori_pqal.json")
    rows = parse(pqal); train, cal, val, test = split(rows)
    yi = lambda ds: [LABELS.index(d["label"]) for d in ds]
    yval = torch.tensor(yi(val), dtype=torch.long); ytest = torch.tensor(yi(test), dtype=torch.long)

    # vectorize val/test
    def tensors(docs):
        xs=[]; ms=[]
        for d in docs:
            ids, mask = encode(d["q"] + " " + d["ab"], vocab, ML)
            xs.append(ids); ms.append(mask)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ms, dtype=torch.float32)
    Xval, Mval = tensors(val); Xtest, Mtest = tensors(test)

    with torch.no_grad():
        Pval = F.softmax(model(Xval, Mval), dim=1)
        Ptest = F.softmax(model(Xtest, Mtest), dim=1)
    pred_val_banded = band(Pval, tau).tolist()
    pred_val_argmax = Pval.argmax(1).tolist()
    pred_test_banded = band(Ptest, tau).tolist()

    mval_banded = metrics(pred_val_banded, yval.tolist())
    mval_argmax = metrics(pred_val_argmax, yval.tolist())
    mtest_banded = metrics(pred_test_banded, ytest.tolist())

    # latency on val, single sample
    lats = []
    for d in val:
        ids, mask = encode(d["q"] + " " + d["ab"], vocab, ML)
        x = torch.tensor([ids], dtype=torch.long); m = torch.tensor([mask], dtype=torch.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(x, m)
        lats.append((time.perf_counter() - t0) * 1000.0)
    lats_sorted = sorted(lats)
    mean_ms = sum(lats) / len(lats)
    rank = min(math.ceil(0.95 * len(lats)), len(lats))
    p95 = lats_sorted[rank - 1]

    result = {
        "day": 16, "date": "2027-01-02",
        "tau": tau,
        "val": {"banded": mval_banded, "argmax": mval_argmax, "n": len(val)},
        "test": {"banded": mtest_banded, "n": len(test)},
        "latency_ms_per_row": {"mean": round(mean_ms, 3), "p95": round(p95, 3),
                               "min": round(min(lats), 3), "max": round(max(lats), 3)},
        "model_size_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 4),
        "cpu": {"logical_cores": os.cpu_count(), "platform": platform.platform(),
                "python": platform.python_version(), "gpu": "none", "torch": torch.__version__},
    }
    out = os.path.join(ROOT, "t11", "day16", "eval_day16.json")
    json.dump(result, open(out, "w"), indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
