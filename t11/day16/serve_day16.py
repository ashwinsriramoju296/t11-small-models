"""T11 D16: stdlib HTTP server standing in for Magnitude/Sastra serving."""
import json, os, re, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
import torch
import torch.nn as nn
import torch.nn.functional as F
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LABELS = ["yes", "no", "maybe"]

def W(t): return re.findall(r"[a-z0-9]+", (t or "").lower())

class Net(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden, num_classes, pad_idx=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.fc1 = nn.Linear(embed_dim, hidden)
        self.fc2 = nn.Linear(hidden, num_classes)
        self.drop = nn.Dropout(0.3)
    def forward(self, x, mask):
        e = self.emb(x); e = e * mask.unsqueeze(-1)
        pooled = e.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        h = torch.relu(self.fc1(pooled)); h = self.drop(h)
        return self.fc2(h)

CKPT = torch.load(os.path.join(ROOT, "t11", "day16", "model_day16.pt"), map_location="cpu", weights_only=False)
VOCAB = CKPT["vocab"]; CFG = CKPT["config"]; TAU = CKPT["tau"]
MODEL = Net(CFG["vocab_size"], CFG["embed_dim"], CFG["hidden"], 3)
MODEL.load_state_dict(CKPT["state_dict"]); MODEL.eval()
MAX_LEN = CFG["max_len"]

def encode(text):
    ids = [VOCAB.get(w, 1) for w in W(text)]
    if len(ids) > MAX_LEN: ids = ids[:MAX_LEN]
    mask = [1] * len(ids)
    if len(ids) < MAX_LEN:
        pad = MAX_LEN - len(ids); ids = ids + [0]*pad; mask = mask + [0]*pad
    return ids, mask

def predict(text):
    ids, mask = encode(text)
    x = torch.tensor([ids], dtype=torch.long); m = torch.tensor([mask], dtype=torch.float32)
    with torch.no_grad():
        P = F.softmax(MODEL(x, m), dim=1)[0]
    idx = int(P.argmax().item()); mx = float(P.max().item())
    label = LABELS[2] if mx < TAU else LABELS[idx]
    return {"label": label, "probs": {LABELS[i]: round(float(P[i].item()), 4) for i in range(3)},
            "max_prob": round(mx, 4), "tau": TAU}

class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "model": "t11-day16-neural", "tau": TAU, "device": "cpu"})
        else:
            self._send(404, {"error": "not found"})
    def do_POST(self):
        if self.path != "/predict":
            self._send(404, {"error": "not found"}); return
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw.decode() or "{}")
        except Exception:
            self._send(400, {"error": "bad json"}); return
        if "text" in body:
            text = body["text"]
        else:
            q = body.get("q", ""); ctx = body.get("context", "")
            text = (q + " " + ctx).strip()
        if not text:
            self._send(400, {"error": "empty text"}); return
        self._send(200, predict(text))
    def log_message(self, *a): pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    httpd = ThreadingHTTPServer(("0.0.0.0", port), H)
    print(f"serving on 0.0.0.0:{port}")
    httpd.serve_forever()
