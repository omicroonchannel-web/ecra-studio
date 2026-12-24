"""Convert the RMSNorm+MTP variant weights to the RetirBas 0.8 vocabulary (266).

Tokenizer vocab 265 (RetirBas 1.1.5) → 266 (RetirBas 0.8): shared token strings
map their embedding row (and every MTP head row); missing tokens are initialized
from the mean of the old subtoken embeddings.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from ecra import evaluate, make_windows, split_contiguous
from ecra.tokenizers import tokenizer_from_dict
from experiments.arch_mtp_rmsnorm import ECRA_MTP_RMSNorm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = ROOT / "runs" / "arch_mtp_rmsnorm" / "seed42" / "best.pt"
TARGET_TOKENIZER = ROOT / "saved_models" / "RetirBas-0.6" / "tokenizer.json"
TARGET_DATA = ROOT / "saved_models" / "RetirBas-0.6" / "tokenized_ids.json"


def convert(source: Path, out: Path) -> dict:
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    target = json.loads(TARGET_TOKENIZER.read_text(encoding="utf-8"))
    old_tok = tokenizer_from_dict(checkpoint["tokenizer"])
    old_state = checkpoint["model_state"]
    old_vocab = old_tok.vocab
    new_vocab = target["vocab"]
    old_index = old_tok.token_to_id
    new_size = len(new_vocab)

    def remap(matrix: torch.Tensor) -> torch.Tensor:
        result = torch.empty(new_size, matrix.shape[1], dtype=matrix.dtype)
        for new_id, token in enumerate(new_vocab):
            if token in old_index:
                result[new_id] = matrix[old_index[token]]
            else:
                result[new_id] = matrix[old_tok.encode(token)].mean(dim=0)
        return result

    new_state = {}
    for key, value in old_state.items():
        if key in ("emb.weight", "head.weight") or key.startswith("extra_heads."):
            new_state[key] = remap(value)
        else:
            new_state[key] = value.clone()
    new_state["head.weight"] = new_state["emb.weight"].clone()
    config = copy.deepcopy(checkpoint["model_config"])
    config["vocab_size"] = new_size
    new_model = ECRA_MTP_RMSNorm(
        vocab_size=new_size,
        d=int(config["d"]),
        n_layers=int(config["n_layers"]),
        dropout=float(config["dropout"]),
        seq_len=int(config["seq_len"]),
        kernel_sizes=tuple(config.get("kernel_sizes", (3, 5, 9))),
        dilations=tuple(config.get("dilations", (1, 2, 4))),
        pw_hidden_mult=int(config.get("pw_hidden_mult", 2)),
        mtp_heads=int(checkpoint.get("mtp_n_heads", 3)),
    )
    new_model.load_state_dict(new_state, strict=True)
    new_checkpoint = copy.deepcopy(checkpoint)
    new_checkpoint.update(
        {
            "model_config": config,
            "model_state": new_state,
            "tokenizer": target,
            "model_name": "RetirBas MTP3 RMSNorm (converted to 0.8 vocab266)",
            "model_version": "0.8-compat-mtp3-rmsnorm",
            "conversion": {
                "source": str(source),
                "source_vocab": len(old_vocab),
                "target_vocab": new_size,
                "dropped_old_only": sorted(set(old_vocab) - set(new_vocab)),
                "new_from_old_subtoken_mean": sorted(set(new_vocab) - set(old_vocab)),
            },
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new_checkpoint, out)
    # Verify compatibility and report initial metrics on 0.8 data.
    ids = json.loads(TARGET_DATA.read_text(encoding="utf-8"))
    _, val_ids, test_ids = split_contiguous(ids, (0.8, 0.1, 0.1))
    val = evaluate(new_model, make_windows(val_ids, 128), batch_size=28, device="cpu").to_dict()
    test = evaluate(new_model, make_windows(test_ids, 128), batch_size=28, device="cpu").to_dict()
    return {"out": str(out), "dropped": sorted(set(old_vocab) - set(new_vocab)), "new": sorted(set(new_vocab) - set(old_vocab)), "val": val, "test": test}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "arch_mtp_rmsnorm" / "seed42_vocab266_init.pt")
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.out), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
