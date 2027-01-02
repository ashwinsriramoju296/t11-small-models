"""T11 D16: small neural classifier trained from scratch on CPU (torch)."""
import json, os, re, time, math, random, platform
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
import numpy as np
import torch
import torch.nn as nn
torch.set_num_threads(1)
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABELS = ["yes", "no", "maybe"]
STOP = {"the","a","an","of","in","and","or","to","was","were","is","are","we","this","that","with","for","on","by","as","at","from","be","been","it","its","these","those","has","have","had","not","no","yes","maybe","than","which","their","our","does","do","did","can","could","may","might","there","what","how","who","when","why","into","also","but","if","any"}

def W(t): return re.findall(r"[a-z0-9]+", (t or "").lower())
def C(t): return [w for w in W(t) if w not in STOP and len(w) > 2]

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

VOCAB_SIZE = 8000
MAX_LEN = 256
EMBED = 128
HIDDEN = 128

def build_vocab(docs, n=VOCAB_SIZE):
    df = {}
    for d in docs:
        for w in set(W(d["q"] + " " + d["ab"])):
            df[w] = df.get(w, 0) + 1
    # word -> idx, with 0 PAD, 1 UNK
    vocab = {}
    for i, (w, _) in enumerate(sorted(df.items(), key=lambda x: -x[1])[:n]):
        vocab[w] = i + 2
    return vocab

def encode(text, vocab, max_len=MAX_LEN):
    ids = [vocab.get(w, 1) for w in W(text)]
    if len(ids) > max_len: ids = ids[:max_len]
    mask = [1] * len(ids)
    # pad
    if len(ids) < max_len:
        pad = max_len - len(ids)
        ids = ids + [0] * pad
        mask = mask + [0] * pad
    return ids, mask

def make_tensors(docs, vocab):
    xs = []; ms = []
    for d in docs:
        ids, mask = encode(d["q"] + " " + d["ab"], vocab)
        xs.append(ids); ms.append(mask)
    X = torch.tensor(xs, dtype=torch.long)
    M = torch.tensor(ms, dtype=torch.float32)
    return X, M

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
    t0 = time.time()
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    pqal = os.path.join(ROOT, "t11", "day01", "ori_pqal.json")
    rows = parse(pqal)
    train, cal, val, test = split(rows)
    yi = lambda ds: [LABELS.index(d["label"]) for d in ds]
    ytr = torch.tensor(yi(train), dtype=torch.long)
    ycal = torch.tensor(yi(cal), dtype=torch.long)
    yval = torch.tensor(yi(val), dtype=torch.long)
    ytest = torch.tensor(yi(test), dtype=torch.long)

    vocab = build_vocab(train)
    V = len(vocab) + 2
    Xtr, Mtr = make_tensors(train, vocab)
    Xcal, Mcal = make_tensors(cal, vocab)
    Xval, Mval = make_tensors(val, vocab)
    Xtest, Mtest = make_tensors(test, vocab)

    # class weights
    counts = torch.bincount(ytr, minlength=3).float()
    sw = 1.0 / (counts + 1); sw = sw / sw.mean()

    torch.manual_seed(0)
    model = Net(V, EMBED, HIDDEN, 3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss(weight=sw)

    EPOCHS = 20
    BATCH = 32
    n = len(train)
    loss_curve = []
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0; nb = 0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            xb = Xtr[idx]; mb = Mtr[idx]; yb = ytr[idx]
            opt.zero_grad()
            logits = model(xb, mb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * len(idx); nb += len(idx)
        epoch_loss /= nb
        # val loss
        model.eval()
        with torch.no_grad():
            vlogits = model(Xval, Mval)
            vloss = loss_fn(vlogits, yval).item()
        loss_curve.append({"epoch": epoch + 1, "train_loss": round(epoch_loss, 6), "val_loss": round(vloss, 6)})
        print(f"epoch {epoch+1:02d} train_loss={epoch_loss:.6f} val_loss={vloss:.6f}")

    # calibrate tau on cal
    model.eval()
    with torch.no_grad():
        Pcal = F.softmax(model(Xcal, Mcal), dim=1)
    best_tau = None; best_key = None
    for tau in [round(x * .05, 2) for x in range(6, 18)]:
        pr = band(Pcal, tau).tolist()
        m = metrics(pr, ycal.tolist())
        key = (m["macro_recall"], m["accuracy"])
        if best_key is None or key > best_key:
            best_key = key; best_tau = tau
    tau = best_tau

    # eval val
    with torch.no_grad():
        Pval = F.softmax(model(Xval, Mval), dim=1)
    pred_val_banded = band(Pval, tau).tolist()
    pred_val_argmax = Pval.argmax(1).tolist()
    mval_banded = metrics(pred_val_banded, yval.tolist())
    mval_argmax = metrics(pred_val_argmax, yval.tolist())

    # eval test
    with torch.no_grad():
        Ptest = F.softmax(model(Xtest, Mtest), dim=1)
    pred_test_banded = band(Ptest, tau).tolist()
    mtest_banded = metrics(pred_test_banded, ytest.tolist())

    train_time = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())

    # save
    ckpt = {
        "state_dict": model.state_dict(),
        "vocab": vocab,
        "config": {"vocab_size": V, "embed_dim": EMBED, "hidden": HIDDEN, "num_classes": 3,
                    "max_len": MAX_LEN, "labels": LABELS},
        "tau": tau,
    }
    out = os.path.join(ROOT, "t11", "day16", "model_day16.pt")
    torch.save(ckpt, out)
    size_mb = os.path.getsize(out) / (1024 * 1024)

    result = {
        "day": 16, "date": "2027-01-02", "owner": "Ashwin Sriramoju",
        "approach": "small neural classifier from scratch (torch CPU): embedding + mean pool + hidden 128 + 3-class head, class-weighted CE, calibrated maybe band on held-out fold",
        "dataset": "PubMedQA ori_pqal.json (1000 records), MIT licence, source https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
        "splits": {"train": len(train), "cal_fold": len(cal), "val": len(val), "test": len(test)},
        "seed": "20261223 then 20261228 stratified (same as day14)",
        "model": {"params": n_params, "vocab_size": V, "embed_dim": EMBED, "hidden": HIDDEN, "max_len": MAX_LEN},
        "epochs": EPOCHS,
        "loss_curve": {"first_epoch": loss_curve[0], "last_epoch": loss_curve[-1]},
        "chosen_tau": tau,
        "val_banded": mval_banded,
        "val_argmax": mval_argmax,
        "test_banded": mtest_banded,
        "model_size_mb": round(size_mb, 4),
        "train_time_s": round(train_time, 3),
        "cpu": {"model_name": platform.processor() or "unknown", "logical_cores": os.cpu_count(),
                "platform": platform.platform(), "python": platform.python_version(), "gpu": "none", "torch": torch.__version__},
    }
    outj = os.path.join(ROOT, "t11", "day16", "train_day16.json")
    json.dump(result, open(outj, "w"), indent=2)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
