"""configs/*.yaml against the facts they rely on: Qwen4's real module names and, when TRL is installed, its real options."""
import re
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CFG = {n: yaml.safe_load((ROOT / "configs" / f"{n}.yaml").read_text()) for n in ("sft", "grpo", "data")}
L = "model.language_model.layers."
# nn.Linear names printed by scripts/inspect_model.py for Qwen/Qwen4-35B-A3B (transformers 5.27)
ADAPTED = [L + "3.self_attn." + x for x in ("q_proj", "k_proj", "v_proj", "o_proj")] \
    + [L + "0.linear_attn." + x for x in ("in_proj_qkv", "in_proj_z", "out_proj")] \
    + [L + "39.mlp.shared_expert." + x for x in ("gate_proj", "up_proj", "down_proj")]
LEFT_ALONE = ["lm_head", "model.visual.blocks.0.attn.qkv", "model.visual.merger.linear_fc1", L + "0.mlp.shared_expert_gate",
              L + "3.self_attn.indexer.index_qk_proj", L + "0.linear_attn.in_proj_a", L + "2.ple.key_proj",
              L + "0.attn_hyper_connection.input_mix_weight_down", "model.language_model.hyper_connection_mixer.input_mix_weight_up"]


def test_lora_targets_the_text_layers_only_and_both_arms_match():
    pattern = CFG["grpo"]["lora"]["target_modules"]
    assert pattern == CFG["sft"]["lora"]["target_modules"]
    assert all(re.fullmatch(pattern, n) for n in ADAPTED) and not any(re.fullmatch(pattern, n) for n in LEFT_ALONE)


def test_quotas_add_up_to_the_documented_split():
    d = CFG["data"]
    assert sum(d["train_quota"].values()) == 10_000 and d["val_size"] == 1_000
    for name, spec in d["sources"].items():
        assert spec.get("revision") or spec.get("sha256"), f"{name} is not pinned"


def test_costly_trl_defaults_are_overridden():
    t = CFG["grpo"]["trainer"]
    assert t["dtype"] == "bfloat16"                               # default float32: 227 GB for this model
    assert 0 < t["max_steps"] <= 300                              # default: three epochs, about 100 GPU-hours
    assert t["max_steps"] % t["save_steps"] == 0                  # the last step is a checkpoint that can be chosen


def test_every_trainer_key_exists_in_the_installed_trl():
    trl = pytest.importorskip("trl")
    from train_grpo import filter_kwargs
    filter_kwargs(trl.AsyncGRPOConfig, CFG["grpo"]["trainer"], strict=True)
    filter_kwargs(trl.SFTConfig, CFG["sft"]["train"], strict=True)


@pytest.mark.parametrize("mode", ["thinking", "off"])
def test_reward_sanity_check_matches_the_mode_being_trained(mode):
    from train_grpo import check_rewards_on_rows, set_mode, trains_thinking
    cfg = deepcopy(CFG["grpo"])
    set_mode(cfg, mode)
    assert trains_thinking(cfg) == (mode == "thinking")
    check_rewards_on_rows(cfg, [{"id": "a", "answer": "7", "kind": "math"}, {"id": "b", "answer": "C", "kind": "choice"}])


def test_an_unquoted_yaml_off_cannot_train_the_wrong_mode():
    from train_grpo import trains_thinking
    cfg = {"trainer": yaml.safe_load("chat_template_kwargs: {reasoning_effort: off}")}
    assert cfg["trainer"]["chat_template_kwargs"]["reasoning_effort"] is False       # YAML 1.1
    with pytest.raises(SystemExit, match="--train-mode"):
        trains_thinking(cfg)


def test_grpo_ends_when_nearly_every_group_has_equal_rewards():
    transformers = pytest.importorskip("transformers")
    from types import SimpleNamespace

    from train_grpo import stop_when_nothing_to_learn

    def stops_at(shares):
        callback, control = stop_when_nothing_to_learn(), transformers.TrainerControl()
        for step, share in enumerate(shares, 1):
            for logs in ({"frac_zero_std_groups": share}, {"loss": 0.1}, None):        # only the first kind counts
                callback.on_log(None, SimpleNamespace(global_step=step), control, logs=logs)
            if control.should_training_stop:
                return step

    assert stops_at([0.95] * 9) == 5
    assert stops_at([0.95] * 4 + [0.5] + [1.0] * 9) == 10          # the count starts again after a step with something to learn
    assert stops_at([0.6] * 50) is None
