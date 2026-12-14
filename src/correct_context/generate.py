"""Manual prefill + decode loop with intervention hooks.

We don't use ``model.generate`` because both project lanes need to touch the
KV cache directly:

* **Steering** edits the cache once, right after prefill (``Intervention.on_prefill``).
* **Eviction** removes cache entries during decoding (``Intervention.on_step``).

Prefill note: we prefill ``prompt[:-1]`` and then feed the final prompt token as
the first decode step. That way a prefill-time cache edit already influences the
*first* generated token (otherwise the first token's logits would come from the
unsteered forward pass).

Position note: we track ``next_pos`` explicitly and pass ``position_ids`` on every
step. If an intervention evicts entries, the cache gets shorter but RoPE positions
keep increasing monotonically, so the model never sees a positional "rewind".
The attention mask / cache_position default to the *actual* cache length, which
is what we want after eviction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache


@dataclass
class GenerationContext:
    """Mutable state shared with interventions during one generation."""

    prompt_ids: torch.Tensor  # (1, prompt_len)
    generated_ids: List[int] = field(default_factory=list)
    next_pos: int = 0
    # Free-form scratch space for interventions (e.g. step boundaries, probe scores, eviction log).
    info: Dict[str, Any] = field(default_factory=dict)


class Intervention:
    """Base class: a no-op. Subclass and override hooks for steering / eviction."""

    name = "none"

    def on_prefill(self, model: PreTrainedModel, cache: DynamicCache, ctx: GenerationContext) -> None:
        """Called once after prefilling prompt[:-1]. May edit ``cache`` in place."""

    def on_step(
        self, model: PreTrainedModel, cache: DynamicCache, ctx: GenerationContext, outputs: Any
    ) -> None:
        """Called after every decode step (after the new token is appended to ``ctx.generated_ids``)."""

    def on_end(self, model: PreTrainedModel, cache: DynamicCache, ctx: GenerationContext) -> None:
        """Called once when generation finishes (also on error). Remove any model hooks here."""

    # Extra keyword arguments for every decode-step forward pass (e.g. output_attentions=True).
    forward_kwargs: Dict[str, Any] = {}

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name}


@dataclass
class GenerationResult:
    text: str
    num_tokens: int
    finish_reason: str  # "stop" | "length"
    seconds: float
    info: Dict[str, Any]
    token_ids: List[int] = field(default_factory=list)


@torch.no_grad()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    stop_ids: List[int],
    max_new_tokens: int = 512,
    intervention: Optional[Intervention] = None,
    output_hidden_states: bool = False,
) -> GenerationResult:
    intervention = intervention or Intervention()
    device = model.device
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    prompt_len = prompt_ids.shape[1]
    assert prompt_len >= 2, "prompt too short"

    cache = DynamicCache()
    ctx = GenerationContext(prompt_ids=prompt_ids)
    t0 = time.time()

    # Prefill all but the last prompt token.
    model(
        prompt_ids[:, :-1],
        past_key_values=cache,
        position_ids=torch.arange(prompt_len - 1, device=device).unsqueeze(0),
        use_cache=True,
    )
    ctx.next_pos = prompt_len - 1
    intervention.on_prefill(model, cache, ctx)

    next_input = prompt_ids[:, -1:]
    finish = "length"
    try:
        for _ in range(max_new_tokens):
            outputs = model(
                next_input,
                past_key_values=cache,
                position_ids=torch.tensor([[ctx.next_pos]], device=device),
                use_cache=True,
                output_hidden_states=output_hidden_states,
                **intervention.forward_kwargs,
            )
            ctx.next_pos += 1
            token = int(torch.argmax(outputs.logits[0, -1]).item())
            if token in stop_ids:
                finish = "stop"
                break
            ctx.generated_ids.append(token)
            intervention.on_step(model, cache, ctx, outputs)
            next_input = torch.tensor([[token]], device=device)
    finally:
        intervention.on_end(model, cache, ctx)

    return GenerationResult(
        text=tokenizer.decode(ctx.generated_ids, skip_special_tokens=True),
        num_tokens=len(ctx.generated_ids),
        finish_reason=finish,
        seconds=time.time() - t0,
        info=ctx.info,
        token_ids=list(ctx.generated_ids),
    )
