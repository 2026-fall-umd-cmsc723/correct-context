"""Eviction mechanics on a tiny random-weight Qwen2 (no downloads, runs on CPU in seconds)."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from correct_context.eviction import Eviction, parse_layers
from correct_context.generate import generate


class FakeTokenizer:
    """Maps characters to token ids; enough for generate()."""

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return {"input_ids": torch.tensor([[3 + (ord(c) % 90) for c in text]])}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=100, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                         attn_implementation="eager")
    return Qwen2ForCausalLM(config).eval()


PROMPT = "what is two plus two?"
N = 40


def run(model, intervention=None, n=N):
    return generate(model, FakeTokenizer(), PROMPT, stop_ids=[], max_new_tokens=n, intervention=intervention)


def test_huge_budget_changes_nothing(model):
    base = run(model)
    for policy in ("oldest", "random", "keynorm", "attention"):
        out = run(model, Eviction(policy, budget=10_000))
        assert out.token_ids == base.token_ids
        assert out.info["eviction"]["evicted"] == 0


@pytest.mark.parametrize("policy", ["oldest", "random", "keynorm", "attention"])
def test_budget_is_respected_and_prompt_is_kept(model, policy):
    ev = Eviction(policy, budget=8)
    out = run(model, ev)
    info = out.info["eviction"]
    assert info["peak_generated_kept"] <= 8
    assert all(p >= info["prompt_len"] for p in info["evicted_positions"])  # prompt never evicted
    assert len(set(info["evicted_positions"])) == len(info["evicted_positions"])
    assert info["evicted"] > 0


def test_eviction_actually_changes_the_computation(model):
    assert run(model, Eviction("oldest", budget=2)).token_ids != run(model).token_ids


@pytest.mark.parametrize("policy", ["oldest", "random", "keynorm", "attention"])
def test_drop_and_mask_agree(model, policy):
    """Physically deleting entries and hiding them with an attention mask are the same computation."""
    drop = run(model, Eviction(policy, budget=6, mode="drop"))
    mask = run(model, Eviction(policy, budget=6, mode="mask"))
    assert drop.token_ids == mask.token_ids
    assert drop.info["eviction"]["evicted_positions"] == mask.info["eviction"]["evicted_positions"]


def test_drop_shrinks_the_cache_and_mask_does_not(model):
    seen = {}

    class Probe(Eviction):
        def on_end(self, model, cache, ctx):
            seen[self.mode] = cache.layers[0].keys.shape[2]
            super().on_end(model, cache, ctx)

    run(model, Probe("oldest", budget=6, mode="drop"))
    run(model, Probe("oldest", budget=6, mode="mask"))
    prompt_len = len(PROMPT)
    assert seen["drop"] <= prompt_len + 6
    assert seen["mask"] == prompt_len + N - 1


def test_oldest_is_a_sliding_window(model):
    info = run(model, Eviction("oldest", budget=5)).info["eviction"]
    assert info["evicted_positions"] == sorted(info["evicted_positions"])
    assert info["evicted_positions"][0] == info["prompt_len"]


def test_layer_selective_differs_from_all_layers_and_cleans_up_hooks(model):
    full = run(model, Eviction("oldest", budget=3, mode="mask"))
    part = run(model, Eviction("oldest", budget=3, layers=[0, 1]))
    assert part.token_ids != full.token_ids
    assert part.token_ids != run(model).token_ids
    assert all(len(layer.self_attn._forward_pre_hooks) == 0 for layer in model.model.layers)


def test_ratio_budget(model):
    info = run(model, Eviction("oldest", ratio=0.25)).info["eviction"]
    generated = N - 1
    assert info["final_kept"] - info["prompt_len"] <= -(-generated // 4) + 1


def test_parse_layers():
    assert parse_layers("all") is None
    assert parse_layers("2-4") == [2, 3, 4]
    assert parse_layers("5,1") == [1, 5]
