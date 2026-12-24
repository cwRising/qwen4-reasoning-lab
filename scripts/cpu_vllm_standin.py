#!/usr/bin/env python3
"""The part of vLLM's HTTP API that TRL's AsyncGRPOTrainer uses, on a CPU, for a small model.

It samples from the real model and from the LoRA adapters the trainer publishes, and returns real log-probabilities, so
training against it is real training. scripts/cpu_grpo_check.py starts it.

    python scripts/cpu_vllm_standin.py HuggingFaceTB/SmolLM2-135M-Instruct --port 8100
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM


class Engine(threading.Thread):
    """Answers waiting requests in batches of one adapter each. Adapters change only between batches."""

    def __init__(self, model_id: str, max_batch: int, seed: int):
        super().__init__(daemon=True)
        torch.manual_seed(seed)
        self.model_id, self.max_batch = model_id, max_batch
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
        self.adapters, self.requests_per_model = set(), {}
        self.waiting, self.paused = [], False
        self.changed, self.in_use = threading.Condition(), threading.Lock()

    def submit(self, payload: dict) -> dict:
        job = {"payload": payload, "done": threading.Event()}
        with self.changed:
            self.waiting.append(job)
            self.changed.notify()
        job["done"].wait()
        return job["result"]

    def pause(self, paused: bool) -> None:
        with self.changed:
            self.paused = paused
            self.changed.notify()

    def load(self, name: str, path: str) -> None:
        with self.in_use:
            if isinstance(self.model, PeftModel):
                self.model.load_adapter(path, adapter_name=name)
            else:
                self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name)
            self.model.eval()
            self.adapters.add(name)

    def unload(self, name: str) -> None:
        with self.in_use:
            if name in self.adapters:
                self.model.delete_adapter(name)
                self.adapters.remove(name)

    def run(self) -> None:
        while True:
            with self.changed:
                self.changed.wait_for(lambda: self.waiting and not self.paused)
            time.sleep(0.03)                                   # requests of one group arrive together
            with self.changed:
                name = self.waiting[0]["payload"]["model"]
                batch = [j for j in self.waiting if j["payload"]["model"] == name][:self.max_batch]
                self.waiting = [j for j in self.waiting if not any(j is b for b in batch)]
            with self.in_use:
                if name in self.adapters:
                    self.model.set_adapter(name)
                if name in self.adapters or not self.adapters:
                    results = self.generate([j["payload"] for j in batch])
                else:                                          # unloaded too early: an error, never another adapter's answer
                    results = [{"error": f"{name} is not loaded"}] * len(batch)
            self.requests_per_model[name] = self.requests_per_model.get(name, 0) + len(batch)
            for job, result in zip(batch, results):
                job["result"] = result
                job["done"].set()

    @torch.inference_mode()
    def generate(self, requests: list[dict]) -> list[dict]:
        prompts = sorted({tuple(r["prompt"]) for r in requests})      # the answers of a GRPO group share theirs: read it once
        ids, mask = (torch.zeros(len(prompts), max(map(len, prompts)), dtype=torch.long) for _ in range(2))
        for row, prompt in enumerate(prompts):                        # padded on the left
            ids[row, -len(prompt):], mask[row, -len(prompt):] = torch.tensor(prompt), 1
        position = (mask.cumsum(-1) - 1).clamp(min=0)
        step = self.model(input_ids=ids, attention_mask=mask, position_ids=position, use_cache=True, logits_to_keep=1)
        copies = torch.tensor([prompts.index(tuple(r["prompt"])) for r in requests])
        past, logits, mask, position = step.past_key_values, step.logits[copies, -1], mask[copies], position[copies, -1:]
        past.batch_select_indices(copies)

        stop = [set(r.get("stop_token_ids") or []) for r in requests]
        temperature = torch.tensor([[r.get("temperature", 1.0)] for r in requests])
        n_top = max(1, max(r.get("logprobs") or 0 for r in requests))
        out = [{"token_ids": [], "token_logprobs": [], "top_logprobs": [], "finish_reason": "length"} for _ in requests]
        rows = list(range(len(requests)))                             # the request each row of the batch belongs to
        while True:
            logprobs = torch.log_softmax(logits.float() / temperature[rows], dim=-1)
            token = torch.multinomial(logprobs.exp(), 1)
            top, top_ids = logprobs.topk(n_top, dim=-1)
            going = []
            for i, row in enumerate(rows):
                t, o = int(token[i]), out[row]
                o["token_ids"].append(t)
                o["token_logprobs"].append(float(logprobs[i, t]))
                o["top_logprobs"].append({f"token_id:{k}": v for k, v in zip(top_ids[i].tolist(), top[i].tolist())})
                if t in stop[row]:
                    o["finish_reason"] = "stop"
                elif len(o["token_ids"]) < requests[row]["max_tokens"]:
                    going.append(i)
            if not going:
                return out
            if len(going) < len(rows):                                # finished answers leave the batch
                rows = [rows[i] for i in going]
                past.batch_select_indices(torch.tensor(going))
                token, mask, position = token[going], mask[going], position[going]
            mask, position = torch.cat([mask, torch.ones(len(rows), 1, dtype=torch.long)], dim=1), position + 1
            step = self.model(input_ids=token, attention_mask=mask, position_ids=position, past_key_values=past, use_cache=True)
            past, logits = step.past_key_values, step.logits[:, -1]


def make_handler(engine: Engine, max_model_len: int):
    metrics = "\n".join((f'vllm:cache_config_info{{kv_cache_size_tokens="{max_model_len * engine.max_batch}"}} 1.0',
                         'vllm:kv_cache_usage_perc{engine="0"} 0.1', 'vllm:num_requests_running{engine="0"} 0',
                         'vllm:num_requests_waiting{engine="0"} 0', 'vllm:num_preemptions_total{engine="0"} 0')) + "\n"
    info = {"vllm_config": {"model_config": {"dtype": "torch.float32", "logprobs_mode": "processed_logprobs"},
                            "lora_config": {"max_lora_rank": 64, "max_loras": 16}, "parallel_config": {"data_parallel_size": 1}}}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def reply(self, body, status: int = 200):
            data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain" if isinstance(body, str) else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            pages = {"/health": {}, "/version": {"version": "0.35.0"}, "/server_info": info, "/metrics": metrics,
                     "/v1/models": {"data": [{"id": engine.model_id, "max_model_len": max_model_len}]},
                     "/served": engine.requests_per_model}          # not vLLM's: which adapters answered how often
            page = pages.get(self.path.split("?")[0])
            self.reply(page) if page is not None else self.reply({"error": self.path}, 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
            path = self.path.split("?")[0]
            if path == "/v1/completions":
                r = engine.submit(body)
                if "error" in r:
                    self.reply(r, 404)
                    return
                self.reply({"choices": [{"index": 0, "text": "", "token_ids": r["token_ids"], "finish_reason": r["finish_reason"],
                                         "logprobs": {"token_logprobs": r["token_logprobs"], "top_logprobs": r["top_logprobs"]}}]})
                return
            if path == "/v1/load_lora_adapter":
                engine.load(body["lora_name"], body["lora_path"])
            elif path == "/v1/unload_lora_adapter":
                engine.unload(body["lora_name"])
            elif path in ("/pause", "/resume"):
                engine.pause(path == "/pause")
            else:
                self.reply({"error": path}, 404)
                return
            self.reply({})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    engine = Engine(a.model, a.max_batch, a.seed)
    engine.start()
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(engine, a.max_model_len)).serve_forever()


if __name__ == "__main__":
    main()
