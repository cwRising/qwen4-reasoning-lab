"""scripts/cpu_vllm_standin.py: each answer comes from the adapter it was asked for, with that adapter's own log-probabilities.
Needs torch, transformers and peft; .github/workflows/training-check.yml has them."""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_answers_and_log_probs_come_from_the_named_adapter(tmp_path):
    from cpu_vllm_standin import Engine, make_handler
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=2, num_key_value_heads=1)
    base, adapters = str(tmp_path / "base"), {}
    transformers.LlamaForCausalLM(config).save_pretrained(base)
    for name in ("v1", "v2"):
        lora = LoraConfig(r=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False)      # random, so the two differ
        adapters[name] = get_peft_model(transformers.LlamaForCausalLM.from_pretrained(base), lora).eval()
        adapters[name].save_pretrained(tmp_path / name)

    engine = Engine(base, max_batch=8, seed=0)
    engine.start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine, 128))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(path, **body):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", json.dumps(body).encode())
        return json.load(urllib.request.urlopen(request, timeout=30))

    for name in adapters:
        post("/v1/load_lora_adapter", lora_name=name, lora_path=str(tmp_path / name))
    for name, model in adapters.items():
        prompt = [3, 7, 11, 2]
        answer = post("/v1/completions", model=name, prompt=prompt, max_tokens=6, temperature=0.7, logprobs=3)["choices"][0]
        with torch.no_grad():
            logits = model(torch.tensor([prompt + answer["token_ids"]])).logits[0].float()
        expected = torch.log_softmax(logits / 0.7, -1)
        assert answer["logprobs"]["token_logprobs"] == pytest.approx(
            [float(expected[len(prompt) - 1 + i, t]) for i, t in enumerate(answer["token_ids"])], abs=1e-4)

    post("/v1/unload_lora_adapter", lora_name="v1")
    with pytest.raises(urllib.error.HTTPError, match="404"):       # an error, never another adapter's answer
        post("/v1/completions", model="v1", prompt=[1], max_tokens=2)
    assert len(post("/v1/completions", model="v2", prompt=[1], max_tokens=2)["choices"][0]["token_ids"]) == 2
    server.shutdown()
