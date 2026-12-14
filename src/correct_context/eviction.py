"""KV-cache eviction during decoding.

The question this module lets us ask: *how much of its own reasoning trace does a
small model need to keep in the KV cache to still get the answer right, and does
it matter which entries we keep?*

How it works. After every decoded token the cache has grown by one entry per
layer. ``Eviction.on_step`` checks a budget on the number of *generated* entries
(the prompt is always kept) and, when over budget, removes the entries with the
lowest "keep score". The policies differ only in that score:

* ``oldest``    keep the most recent entries (sliding window / FIFO).
* ``random``    uniformly random; the control every other policy must beat.
* ``keynorm``   keep entries whose keys have a small L2 norm (Devoto et al. 2024
                observe that low-norm keys receive more attention).
* ``attention`` keep entries that have accumulated the most attention so far,
                plus a protected recent window (H2O, Zhang et al. 2023).

Two ways to remove an entry, which must give identical outputs (tested):

* ``mode="drop"`` physically deletes the key/value rows from every layer. This
  is what a real system does and is what saves memory.
* ``mode="mask"`` leaves the cache intact and hides the entries with an
  attention mask. It is the only way to evict in *some* layers but not others
  (``layers=[...]``), which is what the layer-wise analysis needs.

Positions: ``generate`` passes explicit ``position_ids``, so surviving entries
keep their original RoPE rotation and new tokens keep counting up. Eviction
never "rewinds" position.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Optional, Sequence

import torch

from .generate import GenerationContext, Intervention

POLICIES = ("oldest", "random", "keynorm", "attention")


# --------------------------------------------------------------------------- cache access
def get_kv(cache: Any, layer: int):
    if hasattr(cache, "layers"):  # transformers >= 4.54
        return cache.layers[layer].keys, cache.layers[layer].values
    return cache.key_cache[layer], cache.value_cache[layer]


def set_kv(cache: Any, layer: int, keys: torch.Tensor, values: torch.Tensor) -> None:
    if hasattr(cache, "layers"):
        cache.layers[layer].keys, cache.layers[layer].values = keys, values
    else:
        cache.key_cache[layer], cache.value_cache[layer] = keys, values


def n_layers(cache: Any) -> int:
    return len(cache.layers) if hasattr(cache, "layers") else len(cache.key_cache)


def decoder_layers(model: Any):
    return model.model.layers


# --------------------------------------------------------------------------- intervention
class Eviction(Intervention):
    """Budgeted eviction of generated-token cache entries.

    Exactly one of ``budget`` (absolute number of generated entries kept) or
    ``ratio`` (fraction of the generated entries so far, 0 < ratio <= 1).
    ``recent``: the newest ``recent`` entries are never evicted. Default: half
    the budget for ``attention`` (as in H2O), 0 otherwise.
    ``layers``: evict only in these layers (requires/implies ``mode="mask"``).
    """

    def __init__(
        self,
        policy: str,
        budget: Optional[int] = None,
        ratio: Optional[float] = None,
        recent: Optional[int] = None,
        layers: Optional[Sequence[int]] = None,
        mode: str = "drop",
        seed: int = 0,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"Unknown policy {policy!r}; choose from {POLICIES}")
        if (budget is None) == (ratio is None):
            raise ValueError("Give exactly one of budget or ratio")
        if budget is not None and budget < 1:
            raise ValueError("budget must be >= 1")
        if ratio is not None and not 0 < ratio <= 1:
            raise ValueError("ratio must be in (0, 1]")
        if mode not in ("drop", "mask"):
            raise ValueError("mode must be 'drop' or 'mask'")
        self.policy, self.budget, self.ratio = policy, budget, ratio
        self.recent = recent
        self.layers = sorted(layers) if layers is not None else None
        self.mode = "mask" if self.layers is not None else mode
        self.seed = seed
        self.forward_kwargs = {"output_attentions": True} if policy == "attention" else {}
        size = f"b{budget}" if budget is not None else f"r{ratio:g}"
        where = "" if self.layers is None else f"-L{self.layers[0]}-{self.layers[-1]}"
        self.name = f"{policy}-{size}{where}"
        self._hooks: List[Any] = []

    # ---- bookkeeping -------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "policy": self.policy, "budget": self.budget, "ratio": self.ratio,
                "recent": self.recent, "layers": self.layers, "mode": self.mode, "seed": self.seed}

    def _allowed(self, n_generated: int) -> int:
        if self.budget is not None:
            return self.budget
        return max(1, math.ceil(self.ratio * n_generated))

    def _recent(self, allowed: int) -> int:
        if self.recent is not None:
            return min(self.recent, allowed)
        return allowed // 2 if self.policy == "attention" else 0

    def _key_norms(self, cache: Any, columns: slice) -> torch.Tensor:
        """Mean key L2 norm over layers and heads for the given cache columns -> [n_columns]."""
        total = None
        for layer in range(n_layers(cache)):
            keys, _ = get_kv(cache, layer)
            norms = keys[0, :, columns, :].float().norm(dim=-1).mean(dim=0)
            total = norms if total is None else total + norms
        return (total / n_layers(cache)).cpu()

    # ---- hooks called by generate() -----------------------------------------
    def on_prefill(self, model: Any, cache: Any, ctx: GenerationContext) -> None:
        self.prompt_len = ctx.prompt_ids.shape[1]
        n = self.prompt_len - 1  # entries in the cache right now
        self.live: List[int] = list(range(n))  # original positions still visible
        self.dead: List[int] = []  # evicted positions, in eviction order
        self.next_pos = ctx.next_pos
        self.rng = random.Random(self.seed)
        self.score: Dict[int, float] = {}
        self.peak = 0
        if self.policy == "keynorm":
            for pos, norm in enumerate(self._key_norms(cache, slice(None)).tolist()):
                self.score[pos] = -norm
        if self.mode == "mask":
            self._install_mask_hooks(model)

    def on_step(self, model: Any, cache: Any, ctx: GenerationContext, outputs: Any) -> None:
        pos = ctx.next_pos - 1  # position of the entry this step just added
        self.live.append(pos)
        self.next_pos = ctx.next_pos

        if self.policy == "oldest":
            self.score[pos] = float(pos)
        elif self.policy == "random":
            self.score[pos] = self.rng.random()
        elif self.policy == "keynorm":
            self.score[pos] = -float(self._key_norms(cache, slice(-1, None))[0])
        elif self.policy == "attention":
            if getattr(outputs, "attentions", None) is None:
                raise RuntimeError("attention policy needs attention weights; load the model with "
                                   "attn_implementation='eager'")
            received = sum(a[0, :, -1, :].float().sum(dim=0) for a in outputs.attentions).cpu()
            # Attention columns are cache columns: the live entries in drop mode, every position in mask mode.
            columns = self.live if self.mode == "drop" else range(pos + 1)
            for column, value in zip(columns, received.tolist()):
                self.score[column] = self.score.get(column, 0.0) + value

        generated = [p for p in self.live if p >= self.prompt_len]
        n_generated = pos - self.prompt_len + 1
        allowed = self._allowed(max(n_generated, 1))
        excess = len(generated) - allowed
        if excess > 0:
            recent = self._recent(allowed)
            candidates = generated[: len(generated) - recent] if recent else generated
            victims = sorted(candidates, key=lambda p: (self.score.get(p, 0.0), p))[:excess]
            self._evict(cache, victims)
        self.peak = max(self.peak, sum(p >= self.prompt_len for p in self.live))
        ctx.info["eviction"] = {"evicted": len(self.dead), "peak_generated_kept": self.peak,
                                "final_kept": len(self.live), "evicted_positions": self.dead,
                                "prompt_len": self.prompt_len}

    def on_end(self, model: Any, cache: Any, ctx: GenerationContext) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    # ---- the two removal mechanisms -----------------------------------------
    def _evict(self, cache: Any, victims: List[int]) -> None:
        gone = set(victims)
        if self.mode == "drop":
            keys, _ = get_kv(cache, 0)
            keep = torch.tensor([i for i, p in enumerate(self.live) if p not in gone], device=keys.device)
            for layer in range(n_layers(cache)):
                keys, values = get_kv(cache, layer)
                set_kv(cache, layer, keys.index_select(2, keep.to(keys.device)),
                       values.index_select(2, keep.to(values.device)))
        self.live = [p for p in self.live if p not in gone]
        self.dead.extend(victims)

    def _install_mask_hooks(self, model: Any) -> None:
        layers = decoder_layers(model)
        chosen = range(len(layers)) if self.layers is None else self.layers

        def hook(module, args, kwargs):
            if not self.dead:
                return None
            hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
            q_len, total = hidden.shape[1], self.next_pos + hidden.shape[1]
            mask = kwargs.get("attention_mask")
            if mask is None:
                mask = torch.zeros(1, 1, q_len, total, dtype=hidden.dtype, device=hidden.device)
            else:
                mask = mask.clone()
            hidden_value = False if mask.dtype == torch.bool else torch.finfo(mask.dtype).min
            mask[..., torch.tensor(self.dead, device=mask.device)] = hidden_value
            kwargs["attention_mask"] = mask
            return args, kwargs

        for index in chosen:
            self._hooks.append(layers[index].self_attn.register_forward_pre_hook(hook, with_kwargs=True))


def parse_layers(text: Optional[str]) -> Optional[List[int]]:
    """'all'/None -> None; '0-13' -> [0..13]; '3,5,7' -> [3,5,7]."""
    if text is None or text == "all":
        return None
    out: List[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))
