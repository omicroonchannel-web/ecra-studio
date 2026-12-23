"""Sampling and sliding-window generation for ECRA."""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .model import ECRA


def sample(
    logits: Tensor,
    *,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Sample one token per batch row from ``logits`` of shape ``[B, V]``.

    ``temperature=0`` means greedy decoding.  ``top_k`` is clamped to the
    vocabulary size.  Input logits are never modified in place and the
    temperature is applied exactly once.
    """

    if logits.dim() != 2:
        raise ValueError("sample expects logits of shape [B, V]")
    if logits.size(-1) < 1:
        raise ValueError("logits vocabulary dimension must be non-empty")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if temperature == 0:
        return logits.argmax(dim=-1)
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be a positive integer or None")
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1] or None")

    work = logits.float() / temperature
    vocab = work.size(-1)

    if top_k is not None:
        k = min(int(top_k), vocab)
        kth_values, _ = torch.topk(work, k)
        work = work.masked_fill(work < kth_values[:, -1:], float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(work, dim=-1, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        # Keep the first token whose cumulative probability crosses top_p.
        remove = cumulative - sorted_probs > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        work = sorted_logits.scatter(1, sorted_indices, sorted_logits)

    probs = F.softmax(work, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(
    prompt_ids: Sequence[int] | Tensor,
    model: ECRA,
    max_new_tokens: int = 128,
    temperature: float = 0.9,
    top_k: Optional[int] = 40,
    top_p: Optional[float] = 0.95,
    seq_len: Optional[int] = None,
    repetition_penalty: float = 1.0,
    generator: Optional[torch.Generator] = None,
    device: str | torch.device | None = None,
) -> list[int] | Tensor:
    """Autoregressively continue a prompt using the sliding-window forward.

    Parameters
    ----------
    prompt_ids:
        A 1-D list/tensor (a single sequence) or a 2-D ``[B, T]`` tensor of
        equal-length prompts.
    seq_len:
        Window length.  Defaults to ``model.config.seq_len``.  Only the last
        ``seq_len`` tokens are fed to the model at every step.
    repetition_penalty:
        Values > 1 discourage already-seen tokens (the usual CTRL-style
        penalty).  1.0 disables it.

    Returns
    -------
    New token ids only.  For a 1-D prompt this is ``list[int]``; for a 2-D
    prompt it is a tensor of shape ``[B, max_new_tokens]``.
    """

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")
    if repetition_penalty < 1.0:
        raise ValueError("repetition_penalty must be >= 1.0")
    if seq_len is None:
        seq_len = model.config.seq_len
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2")

    is_single = isinstance(prompt_ids, Tensor) and prompt_ids.dim() == 1
    if isinstance(prompt_ids, Tensor):
        if prompt_ids.dim() not in (1, 2):
            raise ValueError("prompt_ids must be 1-D or 2-D")
        tensor_prompt = prompt_ids
        if tensor_prompt.dim() == 1:
            tensor_prompt = tensor_prompt.unsqueeze(0)
    else:
        values = list(prompt_ids)  # type: ignore[arg-type]
        if values and isinstance(values[0], (list, tuple)):
            raise TypeError("use a 2-D torch.Tensor for batched prompts")
        is_single = True
        tensor_prompt = torch.as_tensor(values, dtype=torch.long).unsqueeze(0)

    if tensor_prompt.size(1) == 0:
        raise ValueError("prompt_ids must contain at least one token")
    if device is None:
        device = next(model.parameters()).device
    x = tensor_prompt.to(device=device, dtype=torch.long)
    batch_size = x.size(0)
    if batch_size == 0:
        raise ValueError("prompt batch must be non-empty")

    was_training = model.training
    model.eval()
    generated: list[Tensor] = []
    try:
        for _ in range(max_new_tokens):
            window = x[:, -seq_len:]
            logits, _ = model(window)
            next_logits = logits[:, -1, :].float()

            if repetition_penalty > 1.0:
                next_logits = next_logits.clone()
                for row in range(batch_size):
                    seen = torch.unique(x[row])
                    selected = next_logits[row, seen]
                    penalised = torch.where(
                        selected < 0, selected * repetition_penalty, selected / repetition_penalty
                    )
                    next_logits[row, seen] = penalised

            next_token = sample(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
            generated.append(next_token)
            x = torch.cat((x, next_token.unsqueeze(1)), dim=1)
    finally:
        model.train(was_training)

    if max_new_tokens == 0:
        if is_single:
            return []
        return torch.empty((batch_size, 0), dtype=torch.long)

    result = torch.stack(generated, dim=1)
    if is_single:
        return result[0].detach().cpu().tolist()
    return result.detach().cpu()
