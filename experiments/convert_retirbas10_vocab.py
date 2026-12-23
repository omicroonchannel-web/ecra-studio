"""Convert RetirBas 1.0 (vocab 265) weights to the RetirBas 0.8 tokenizer (vocab 266).

Used before distilling ensemble 0.8 into the d=72 RetirBas 1.0 student
(which became RetirBas 1.1).  Shared token strings keep their embedding row;
tokens present only in the target tokenizer are initialized as the mean of
the old tokenizer's subtoken embeddings; old-only tokens are dropped.

Example from the project root:
    python experiments/convert_retirbas10_vocab.py \
      --out runs/distill/retirbas10_compat_vocab266.pt
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from ecra import ECRA
from ecra.tokenizers import tokenizer_from_dict

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "saved_models" / "RetirBas-1.0" / "best.pt"
DEFAULT_TARGET_TOKENIZER = ROOT / "saved_models" / "RetirBas-0.6" / "tokenizer.json"
DEFAULT_OUT = ROOT / "runs" / "distill" / "retirbas10_compat_vocab266.pt"


def convert(source: Path, target_tokenizer: Path, out: Path) -> dict:
    old_ckpt = torch.load(source, map_location="cpu", weights_only=True)
    target = json.loads(target_tokenizer.read_text(encoding="utf-8"))
    old_tok = tokenizer_from_dict(old_ckpt["tokenizer"])
    old_state = old_ckpt["model_state"]
    old_emb = old_state["emb.weight"].float()
    d = old_emb.shape[1]

    new_vocab = target["vocab"]
    new_emb = torch.zeros(len(new_vocab), d, dtype=old_emb.dtype)
    missing: list[tuple[int, str, list[int]]] = []
    dropped = sorted(set(old_tok.vocab) - set(new_vocab))
    for new_id, token in enumerate(new_vocab):
        if token in old_tok.token_to_id:
            new_emb[new_id] = old_emb[old_tok.token_to_id[token]]
        else:
            enc = old_tok.encode(token)
            new_emb[new_id] = old_emb[enc].mean(dim=0)
            missing.append((new_id, token, enc))
    new_state = copy.deepcopy(dict(old_state))
    new_state["emb.weight"] = new_emb
    new_state["head.weight"] = new_emb.clone()
    config = dict(old_ckpt["model_config"])
    config["vocab_size"] = len(new_vocab)
    model = ECRA(**config)
    model.load_state_dict(new_state, strict=True)

    out_ckpt = copy.deepcopy(old_ckpt)
    out_ckpt.update(
        {
            "model_config": config,
            "model_state": new_state,
            "tokenizer": target,
            "model_name": "RetirBas 1.0 (converted to 0.8 vocab266)",
            "model_version": "1.0-compat-266",
            "conversion": {
                "source": str(source),
                "target_tokenizer": str(target_tokenizer),
                "mapped_shared_tokens": len(new_vocab) - len(missing),
                "new_tokens_from_old_subtoken_mean": missing,
                "dropped_old_tokens": dropped,
            },
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, out)
    return {"out": str(out), "mapped": len(new_vocab) - len(missing), "new": missing, "dropped": dropped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target-tokenizer", type=Path, default=DEFAULT_TARGET_TOKENIZER)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    result = convert(args.source, args.target_tokenizer, args.out)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
