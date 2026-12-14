"""End-to-end sweep on a tiny random model with fake problems: files, summary rows, resume."""

import json

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from correct_context import sweep
from correct_context.data import Problem
from correct_context.sweep import format_table, mcnemar_p, run_sweep, wilson


class FakeTokenizer:
    eos_token_id = 1

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": torch.tensor([[3 + (ord(c) % 90) for c in text]])}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return "|".join(m["content"] for m in messages)[:30]


def test_sweep_end_to_end_and_resume(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, attn_implementation="eager")).eval()
    problems = [Problem(f"p{i}", f"question {i}", str(i), "fake") for i in range(3)]
    monkeypatch.setattr(sweep, "load_problems", lambda *a, **k: problems)
    kwargs = dict(policies=["oldest", "attention"], budgets=[4], ratios=[0.5], max_new_tokens=20,
                  out_dir=str(tmp_path / "run"), model=model, tokenizer=FakeTokenizer(), verbose=False)
    result = run_sweep("org/fake-model", "gsm8k", **kwargs)
    names = [r["name"] for r in result["rows"]]
    assert names == ["baseline", "oldest-b4", "oldest-r0.5", "attention-b4", "attention-r0.5"]
    for name in names:
        assert len((tmp_path / "run" / f"{name}.jsonl").read_text().splitlines()) == 3
    row = result["rows"][1]
    assert row["mean_evicted"] > 0 and 0 < row["mean_final_kept_frac"] < 1
    assert {"wins_vs_baseline", "losses_vs_baseline", "mcnemar_p"} <= set(row)
    assert json.loads((tmp_path / "run" / "summary.json").read_text())["rows"] == result["rows"]
    assert "oldest-b4" in format_table(result["rows"])

    # Rerunning does no new generation: every record is reused.
    calls = []
    real = sweep.evaluate_problems.__globals__["generate"]
    monkeypatch.setitem(sweep.evaluate_problems.__globals__, "generate",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    again = run_sweep("org/fake-model", "gsm8k", **kwargs)
    assert calls == [] and again["rows"] == result["rows"]


def test_stats_helpers():
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(0, 10) < 0.01


def test_recent_frac_names_settings_and_protects_window(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, attn_implementation="eager")).eval()
    problems = [Problem(f"p{i}", f"question {i}", str(i), "fake") for i in range(2)]
    monkeypatch.setattr(sweep, "load_problems", lambda *a, **k: problems)
    result = run_sweep("org/fake-model", "gsm8k", policies=["random"], budgets=[6], recent_frac=0.5,
                       max_new_tokens=20, out_dir=str(tmp_path / "run"), model=model,
                       tokenizer=FakeTokenizer(), verbose=False)
    assert [r["name"] for r in result["rows"]] == ["baseline", "random-b6-rw3"]
    for line in (tmp_path / "run" / "random-b6-rw3.jsonl").read_text().splitlines():
        info = json.loads(line)["intervention_info"].get("eviction")
        if info and info["evicted_positions"]:
            newest = info["prompt_len"] + info["evicted"] + (info["final_kept"] - info["prompt_len"]) - 1
            # The three newest generated positions are never evicted.
            assert all(p <= newest - 3 for p in info["evicted_positions"])
