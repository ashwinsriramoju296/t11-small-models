"""Track 11 Day 12 - served path on CPU: extractive picker + few-shot label.

OpenAI-style local endpoint (stdlib http.server only, no GPU):
  GET  /v1/models
  POST /v1/chat/completions

Backend:
  stage 1: extractive overlap sentence picker over the abstract (day06 style).
           The sentence is copied verbatim from the abstract, so grounding is 1.0.
  stage 2: constrained single-token label decision on the base model
           (SmolLM2-135M-Instruct) with a 3-example few-shot prompt
           (one example per class, taken from the train split).

Answer format: `<label> <one verbatim sentence from the abstract>`.

Usage:
  python t11/day12/serve.py --port 8122 --log t11/day12/serve_log.jsonl
  python t11/day12/serve.py --client --port 8122 --n 3
"""
import argparse
import json
import os
import re
import threading
import time
import uuid
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# ROOT points at repo root when file is t11/day12/serve.py
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
TRAIN = os.path.join(ROOT, "t11", "day03", "train_full.jsonl")
VAL = os.path.join(ROOT, "t11", "day03", "val_full.jsonl")
LABELS = ["yes", "no", "maybe"]
MAX_LEN = 1024
STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "was", "were", "is", "are",
        "we", "this", "that", "with", "for", "on", "by", "as", "at", "from", "be",
        "been", "it", "its", "these", "those", "has", "have", "had", "not", "no",
        "yes", "maybe", "than", "which", "their", "our", "does", "do", "did", "can",
        "could", "may", "might", "there", "what", "how", "who", "when", "why", "into",
        "also", "but", "if", "any"}

SYSTEM = ("You answer biomedical questions from the given abstracts. "
          "Use only the abstracts. Answer with one word first: yes, no or maybe. "
          "Then give one sentence that cites the abstract.")

STATE = {"log": None, "lock": threading.Lock(), "model": None, "tok": None,
         "examples": [], "label_ids": None}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def content_words(text):
    return [w for w in words(text) if w not in STOP and len(w) > 2]


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text)
    return [p.strip() for p in parts if len(words(p)) >= 5]


def parse_prompt(user_text):
    abstract = user_text.split("\n\nQuestion:")[0]
    if abstract.startswith("Abstracts:"):
        abstract = abstract[len("Abstracts:"):]
    tail = user_text.split("\n\nQuestion:")
    question = tail[1].split("\nAnswer:")[0].strip() if len(tail) > 1 else user_text
    return abstract.strip(), question.strip()


def pick_sentence(abstract, question):
    sents = split_sentences(abstract)
    if not sents:
        return abstract.strip()
    qset = set(content_words(question))
    best, best_score = sents[0], -1.0
    for s in sents:
        sset = set(content_words(s))
        if not qset or not sset:
            score = 0.0
        else:
            score = len(qset & sset) / len(qset)
        if score > best_score:
            best, best_score = s, score
    return best


def load_examples():
    examples = []
    if not os.path.exists(TRAIN):
        return examples
    by_label = {l: [] for l in LABELS}
    with open(TRAIN, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            msgs = json.loads(line)
            user = msgs[1]["content"]
            abstract, question = parse_prompt(user)
            label = None
            if len(msgs) > 2:
                label = msgs[2]["content"].split()[0].lower().strip(".,:")
            if label in by_label and len(by_label[label]) == 0:
                by_label[label].append({"abstract": abstract, "question": question,
                                       "label": label})
    for l in LABELS:
        examples.extend(by_label[l])
    return examples


def build_fewshot_prompt(abstract, question):
    parts = ["Answer each question with one word: yes, no or maybe, based only on the abstract.\n"]
    for ex in STATE["examples"]:
        parts.append("Abstract: " + ex["abstract"][:300])
        parts.append("Question: " + ex["question"])
        parts.append("Answer: " + ex["label"] + "\n")
    parts.append("Abstract: " + abstract[:300])
    parts.append("Question: " + question)
    parts.append("Answer:")
    user = "\n".join(parts)
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user}]
    return STATE["tok"].apply_chat_template(msgs, tokenize=False,
                                           add_generation_prompt=True)


def fewshot_label(abstract, question):
    tok = STATE["tok"]
    model = STATE["model"]
    if model is None or tok is None or not STATE["examples"]:
        # fallback to simple prior: yes
        return "yes"
    prompt = build_fewshot_prompt(abstract, question)
    ids = tok(prompt, add_special_tokens=False, return_tensors="pt",
              truncation=True, max_length=MAX_LEN, truncation_side="left").input_ids
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, -1]
    scores = [float(logits[i]) for i in STATE["label_ids"]]
    return LABELS[max(range(3), key=lambda k: scores[k])]


def init_model():
    if STATE["model"] is not None:
        return
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    model.eval()
    STATE["tok"] = tok
    STATE["model"] = model
    STATE["examples"] = load_examples()
    STATE["label_ids"] = [tok.encode(" " + w, add_special_tokens=False)[0]
                          for w in LABELS]


def handle_chat(payload):
    t0 = time.time()
    msgs = payload.get("messages") or []
    user_text = ""
    for m in msgs:
        if m.get("role") == "user":
            user_text = m.get("content", "")
    abstract, question = parse_prompt(user_text)
    picked = pick_sentence(abstract, question)
    init_model()
    label = fewshot_label(abstract, question)
    answer = (label + " " + picked).strip()
    reply = {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", "t11-day12-served-picker-fewshot"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": len(user_text.split()),
                  "completion_tokens": len(answer.split()),
                  "total_tokens": len(user_text.split()) + len(answer.split())},
    }
    meta = {"seconds": round(time.time() - t0, 2), "picked_sentence": picked,
            "fewshot_label": label, "served_label": label, "adapter": None}
    return reply, meta


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._send(200, {"object": "list", "data": [{"id": "t11-day12-served-picker-fewshot",
                                                          "object": "model"}]})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send(400, {"error": "invalid json"})
            return
        reply, meta = handle_chat(payload)
        if STATE["log"]:
            with STATE["lock"]:
                with open(STATE["log"], "a") as handle:
                    handle.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                            "request": payload, "response": reply, "meta": meta}) + "\n")
        self._send(200, reply)

    def log_message(self, *args):
        return


def client(port, n):
    rows = []
    with open(VAL, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                obj = json.loads(line)
                rows.append(obj if isinstance(obj, list) else obj.get("messages", obj))
    print("client: sending", n, "real val rows to http://127.0.0.1:%d/v1/chat/completions" % port)
    for row in rows[:n]:
        msgs = row if isinstance(row, list) else row["messages"]
        payload = {"model": "t11-day12-served-picker-fewshot",
                   "messages": [{"role": "system", "content": msgs[0]["content"]},
                                {"role": "user", "content": msgs[1]["content"]}]}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                    data=json.dumps(payload).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            reply = json.loads(resp.read().decode("utf-8"))
            status = resp.status
        gold = msgs[2]["content"].split()[0].lower().strip(".,:")
        content = reply["choices"][0]["message"]["content"]
        label = content.split()[0] if content.split() else ""
        print(json.dumps({"http_status": status, "gold_label": gold,
                          "returned_label": label, "label_match": label == gold}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8122)
    ap.add_argument("--log", default="t11/day12/serve_log.jsonl")
    ap.add_argument("--client", action="store_true")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    if args.client:
        client(args.port, args.n)
        return
    STATE["log"] = args.log
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    init_model()
    print("serving picker + few-shot label (base model on CPU)", flush=True)
    print("examples:", [(e["label"], e["question"][:50]) for e in STATE["examples"]], flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("serving on http://127.0.0.1:%d  log=%s" % (args.port, args.log), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
