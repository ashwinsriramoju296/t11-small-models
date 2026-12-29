"""Track 11 Day 11 - served path on CPU.

OpenAI-style local endpoint (stdlib http.server only, no GPU, no FastAPI):
  GET  /v1/models
  POST /v1/chat/completions

Backend (no model, no adapter on the served path):
  stage 1: extractive overlap sentence picker over the abstracts (day06 style)
  stage 2: label from the day 09 cue rule (MAYBE_CUES / NO_CUES)
Every request/response pair is appended to --log (default t11/day11/serve_log.jsonl).

Usage:
  python t11/day11/serve.py --port 8111 --log t11/day11/serve_log.jsonl
  python t11/day11/serve.py --client --port 8111 --n 3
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

VAL = "t11/day03/val_full.jsonl"
LABELS = ["yes", "no", "maybe"]
STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "was", "were", "is", "are",
        "we", "this", "that", "with", "for", "on", "by", "as", "at", "from", "be",
        "been", "it", "its", "these", "those", "has", "have", "had", "not", "no",
        "yes", "maybe", "than", "which", "their", "our", "does", "do", "did", "can",
        "could", "may", "might", "there", "what", "how", "who", "when", "why", "into",
        "also", "but", "if", "any"}
MAYBE_CUES = ["may ", "might ", "could ", "possibly", "unclear", "not clear",
              "inconclusive", "remains to be", "further studies", "further research",
              "not known", "unknown", "remains unclear"]
NO_CUES = ["did not", "does not", "do not", "was not", "were not", "is not", "are not",
           "no significant", "no association", "no evidence", "no difference",
           "no effect", "no benefit", "no increase", "no relationship", "failed to",
           "did not improve", "did not reduce", "not associated", "not predictive",
           "cannot", "can not", "could not", "without", "neither", "no improvement"]
SYSTEM = "You answer biomedical questions. Reply with one word: yes, no or maybe."

STATE = {"log": None, "lock": threading.Lock()}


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


def rule_label(sentence):
    low = " " + " ".join(words(sentence)) + " "
    for cue in MAYBE_CUES:
        if cue in low:
            return "maybe"
    for cue in NO_CUES:
        if cue in low:
            return "no"
    return "yes"


def handle_chat(payload):
    t0 = time.time()
    msgs = payload.get("messages") or []
    user_text = ""
    for m in msgs:
        if m.get("role") == "user":
            user_text = m.get("content", "")
    abstract, question = parse_prompt(user_text)
    picked = pick_sentence(abstract, question)
    label = rule_label(picked)
    answer = (label + " " + picked).strip()
    reply = {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", "t11-day11-served-picker-rule"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": len(user_text.split()),
                  "completion_tokens": len(answer.split()),
                  "total_tokens": len(user_text.split()) + len(answer.split())},
    }
    meta = {"seconds": round(time.time() - t0, 2), "picked_sentence": picked,
            "rule_label": label, "served_label": label, "adapter": None}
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
            self._send(200, {"object": "list", "data": [{"id": "t11-day11-served-picker-rule",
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
    with open(VAL) as handle:
        for line in handle:
            line = line.strip()
            if line:
                obj = json.loads(line)
                rows.append(obj if isinstance(obj, list) else obj.get("messages", obj))
    print("client: sending", n, "real val rows to http://127.0.0.1:%d/v1/chat/completions" % port)
    for row in rows[:n]:
        msgs = row if isinstance(row, list) else row["messages"]
        payload = {"model": "t11-day11-served-picker-rule",
                   "messages": [{"role": "system", "content": msgs[0]["content"]},
                                {"role": "user", "content": msgs[1]["content"]}]}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                    data=json.dumps(payload).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            reply = json.loads(resp.read().decode("utf-8"))
            status = resp.status
        gold = msgs[2]["content"].split()[0].lower().strip(".,:")
        content = reply["choices"][0]["message"]["content"]
        label = content.split()[0] if content.split() else ""
        print(json.dumps({"http_status": status, "gold_label": gold,
                          "returned_label": label, "label_match": label == gold,
                          "returned_sentence": content[len(label):].strip()[:160],
                          "usage": reply["usage"]}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8111)
    ap.add_argument("--log", default="t11/day11/serve_log.jsonl")
    ap.add_argument("--client", action="store_true")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    if args.client:
        client(args.port, args.n)
        return
    STATE["log"] = args.log
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)
    print("serving picker + cue rule (no model, no adapter)", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("serving on http://127.0.0.1:%d  log=%s" % (args.port, args.log), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
