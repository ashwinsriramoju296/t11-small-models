"""Track 11 Day 8 - CPU-only serving check with an OpenAI-style local endpoint.

A plain http.server shim (stdlib only, no GPU, no FastAPI) on 127.0.0.1 that
answers the OpenAI chat completions shape:

  GET  /v1/models
  POST /v1/chat/completions

Backend (best Day 8 artifact, no GPU):
  stage 1: extractive overlap picker over the abstracts in the user message
  stage 2: label from the Day 8 class-balanced label-only LoRA adapter
           (forced argmax over the 3 label tokens) plus the cue rule bonus,
           same logic as two_stage.py
If no --adapter is given it serves the picker plus rule only (no model).

Every request and response pair is appended to t11/day08/serve_log.jsonl.

Usage:
  python serve_shim.py --port 8099 --adapter t11/day08/ckpt_best --log t11/day08/serve_log.jsonl
  python serve_shim.py --client --port 8099 --n 3      # sends real val rows, prints pairs
"""
import argparse
import json
import re
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VAL = "t11/day01/val.jsonl"
OUT_DIR = "t11/day08"
LABELS = ["yes", "no", "maybe"]
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
MAX_LEN = 512
BONUS = 8.0
SYSTEM = "You answer biomedical questions. Reply with one word: yes, no or maybe."
STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "was", "were", "is",
        "are", "we", "this", "that", "with", "for", "on", "by", "as", "at",
        "from", "be", "been", "it", "its", "these", "those", "has", "have",
        "had", "not", "no", "yes", "maybe", "than", "which", "their", "our",
        "does", "do", "did", "can", "could", "may", "might", "there", "what",
        "how", "who", "when", "why", "into", "also", "but", "if", "any"}
MAYBE_CUES = ["may ", "might ", "could ", "possibly", "unclear", "uncertain",
              "not clear", "inconclusive", "not known", "remains to be",
              "need for further", "further studies", "further research"]
NO_CUES = ["did not", "does not", "do not", "was not", "were not", "is not",
           "are not", "no significant", "no association", "not associated",
           "no evidence", "no difference", "no effect", "no benefit",
           "no increase", "no relationship", "no correlation", "failed to",
           "fail to", "cannot", "can not", "could not", "not support",
           "without", "neither", "no improvement", "not improve", "no impact",
           "not predictive", "no correlation", "no influence", "no better"]

STATE = {"log": None, "lock": threading.Lock(), "adapter": None,
         "model": None, "tok": None, "lab_ids": None}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def content(text):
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
    qc = set(content(question))
    best, best_score = "", -1.0
    for s in sents:
        score = len(qc & set(content(s))) / max(1, len(qc))
        if score > best_score:
            best, best_score = s, score
    if not best and sents:
        best = sents[0]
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


def load_model(adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    lab_ids = {lab: tok(" " + lab, add_special_tokens=False).input_ids[0] for lab in LABELS}
    STATE.update({"model": model, "tok": tok, "lab_ids": lab_ids, "adapter": adapter})


def score_label(user_text, picked, rule):
    scores = {lab: 0.0 for lab in LABELS}
    if STATE["model"] is not None:
        import torch
        tok = STATE["tok"]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt",
                  truncation=True, max_length=MAX_LEN).input_ids
        with torch.no_grad():
            logits = STATE["model"](input_ids=ids).logits[0, -1]
        scores = {lab: round(float(logits[STATE["lab_ids"][lab]]), 3) for lab in LABELS}
    boosted = dict(scores)
    boosted[rule] = boosted.get(rule, 0.0) + BONUS
    return max(LABELS, key=lambda k: boosted[k]), scores


def handle_chat(payload):
    t0 = time.time()
    msgs = payload.get("messages") or []
    user_text = ""
    for m in msgs:
        if m.get("role") == "user":
            user_text = m.get("content", "")
    abstract, question = parse_prompt(user_text)
    picked = pick_sentence(abstract, question)
    rule = rule_label(picked)
    label, scores = score_label(user_text, picked, rule)
    answer = (label + " " + picked).strip()
    reply = {
        "id": "chatcmpl-" + uuid.uuid4().hex[:12],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": payload.get("model", "t11-day08-balanced-picker"),
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": answer},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": len(user_text.split()),
            "completion_tokens": len(answer.split()),
            "total_tokens": len(user_text.split()) + len(answer.split()),
        },
    }
    return reply, {"seconds": round(time.time() - t0, 2), "picked_sentence": picked,
                   "rule_label": rule, "model_scores": scores, "adapter": STATE["adapter"]}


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
            self._send(200, {"object": "list", "data": [{
                "id": "t11-day08-balanced-picker", "object": "model", "owned_by": "track11",
                "root": BASE, "adapter": STATE["adapter"]}]})
        else:
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return
        reply, meta = handle_chat(payload)
        if STATE["log"]:
            with STATE["lock"]:
                with open(STATE["log"], "a") as handle:
                    handle.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                             "request": payload, "response": reply,
                                             "meta": meta}) + "\n")
        self._send(200, reply)

    def log_message(self, fmt, *args):
        return


def client(port, n):
    rows = []
    with open(VAL) as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    print("client: sending", n, "real val rows to http://127.0.0.1:%d/v1/chat/completions" % port)
    for row in rows[:n]:
        msgs = row["messages"]
        payload = {"model": "t11-day08-balanced-picker",
                   "messages": [{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": msgs[1]["content"]}]}
        req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                     data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            reply = json.loads(resp.read().decode("utf-8"))
        gold = msgs[2]["content"].split()[0]
        content_out = reply["choices"][0]["message"]["content"]
        print(json.dumps({"http_status": resp.status, "gold_label": gold,
                          "status": reply["object"], "answer": content_out[:160],
                          "label_match": content_out.split()[0] == gold,
                          "usage": reply["usage"]}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--log", default=OUT_DIR + "/serve_log.jsonl")
    ap.add_argument("--client", action="store_true")
    ap.add_argument("--n", type=int, default=3)
    args = ap.parse_args()
    if args.client:
        client(args.port, args.n)
        return
    STATE["log"] = args.log
    if args.adapter:
        print("loading base model + adapter", args.adapter, flush=True)
        load_model(args.adapter)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("serving on http://127.0.0.1:%d  adapter=%s  log=%s" % (
        args.port, args.adapter or "none (picker+rule)", args.log), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
