"""Model registry and loading.

Every experiment refers to a model by a short key (e.g. ``qwen2.5-math-1.5b``)
so swapping in newer small models is a one-line registry addition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

# Instruction used for every model so answers are comparable and gradable.
DEFAULT_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    # Extra kwargs forwarded to tokenizer.apply_chat_template (e.g. enable_thinking for Qwen3).
    chat_template_kwargs: Dict[str, Any] = field(default_factory=dict)
    system_prompt: Optional[str] = None
    notes: str = ""


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec("qwen2.5-math-1.5b", "Qwen/Qwen2.5-Math-1.5B-Instruct", notes="Proposal default."),
        ModelSpec("qwen2.5-math-7b", "Qwen/Qwen2.5-Math-7B-Instruct", notes="Proposal default (large)."),
        ModelSpec("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", notes="General (non-math) control."),
        ModelSpec("qwen3-0.6b", "Qwen/Qwen3-0.6B", {"enable_thinking": False}),
        ModelSpec("qwen3-1.7b", "Qwen/Qwen3-1.7B", {"enable_thinking": False}),
        ModelSpec("qwen3-4b", "Qwen/Qwen3-4B", {"enable_thinking": False}),
        ModelSpec("qwen3-1.7b-think", "Qwen/Qwen3-1.7B", {"enable_thinking": True}, notes="Long traces."),
        ModelSpec("llama3.2-1b", "meta-llama/Llama-3.2-1B-Instruct", notes="Gated on HF."),
        ModelSpec("llama3.2-3b", "meta-llama/Llama-3.2-3B-Instruct", notes="Gated on HF."),
    ]
}


def get_spec(key_or_hf_id: str) -> ModelSpec:
    """Look up a registered model, or wrap an arbitrary HF id so ad-hoc models still work."""
    if key_or_hf_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[key_or_hf_id]
    if "/" in key_or_hf_id:
        return ModelSpec(key_or_hf_id.split("/")[-1].lower(), key_or_hf_id)
    raise KeyError(f"Unknown model '{key_or_hf_id}'. Known: {sorted(MODEL_REGISTRY)} (or pass an HF id).")


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(
    spec: ModelSpec,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    attn_implementation: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """``attn_implementation="eager"`` is required for anything that reads attention weights."""
    device = device or default_device()
    if dtype is None:  # bfloat16 is fast on GPU/MPS but very slow on CPU
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    kwargs: Dict[str, Any] = {"dtype": dtype}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kwargs).to(device)
    model.eval()
    return model, tokenizer


def build_prompt(
    spec: ModelSpec, tokenizer: PreTrainedTokenizerBase, question: str, style: str = "user"
) -> str:
    """``style="user"``: instruction appended to the user turn (this repo's default).
    ``style="system"``: instruction as the system prompt and the bare problem as the user turn,
    which is the format the steering experiments (kv-cache-manipulation) use; pick it when the
    numbers must be comparable with theirs."""
    messages: List[Dict[str, str]] = []
    if style == "system":
        messages.append({"role": "system", "content": DEFAULT_INSTRUCTION})
        messages.append({"role": "user", "content": question})
    elif style == "user":
        if spec.system_prompt:
            messages.append({"role": "system", "content": spec.system_prompt})
        messages.append({"role": "user", "content": f"{question}\n{DEFAULT_INSTRUCTION}"})
    else:
        raise ValueError("style must be 'user' or 'system'")
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **spec.chat_template_kwargs
    )


def stop_token_ids(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> List[int]:
    ids = set()
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, int):
        ids.add(gen_eos)
    elif gen_eos:
        ids.update(gen_eos)
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return sorted(ids)
