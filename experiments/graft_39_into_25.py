"""Graft RetirBas 3.9 weights into the RetirBas 2.5 architecture.

See ``ecra/graft.py`` for the Spectral Graft mechanism.  This companion script
writes a normal 2.5-shaped checkpoint (no router, no second network) and reports
the raw validation loss before/after the direct graft.

Example:
    python experiments/graft_39_into_25.py --alpha 0.002
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ecra import ECRA, evaluate, make_windows, split_contiguous
from ecra.graft import graft_state_dicts
from ecra.training import load_model_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "saved_models" / "RetirBas-3.9"
TGT_DIR = ROOT / "saved_models" / "RetirBas-2.5"
DEFAULT_OUT = ROOT / "runs" / "graft" / "RetirBas39_to_25_alpha002"


def evaluate_state(state: dict[str, torch.Tensor], tokenized_ids: list[int]) -> float:
    _, target_ckpt = load_model_from_checkpoint(TGT_DIR / "best.pt")
    model = ECRA(**target_ckpt["model_config"])
    model.load_state_dict(state)
    model.eval()
    _, val_ids, _ = split_contiguous(tokenized_ids, (0.8, 0.1, 0.1))
    metrics = evaluate(model, make_windows(val_ids, 128), batch_size=32, device="cpu")
    return float(metrics.to_dict()["loss"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", type=float, default=0.002, help="strength of the compressed 3.9 block in 2.5")
    parser.add_argument("--ridge", type=float, default=1e-3, help="ridge for the token-embedding latent bridge")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sweep", type=float, nargs="*", help="optional validation sweep; does not save checkpoints")
    args = parser.parse_args(argv)

    source_ckpt = torch.load(SRC_DIR / "best.pt", map_location="cpu", weights_only=True)
    target_ckpt = torch.load(TGT_DIR / "best.pt", map_location="cpu", weights_only=True)
    source_vocab = json.loads((SRC_DIR / "tokenizer.json").read_text(encoding="utf-8"))["vocab"]
    target_vocab = json.loads((TGT_DIR / "tokenizer.json").read_text(encoding="utf-8"))["vocab"]
    tokenized_ids = json.loads((TGT_DIR / "tokenized_ids.json").read_text(encoding="utf-8"))
    baseline_loss = evaluate_state(target_ckpt["model_state"], tokenized_ids)

    sweep: dict[str, float] = {"0": baseline_loss}
    for alpha in args.sweep or []:
        state, _ = graft_state_dicts(
            source_ckpt["model_state"], target_ckpt["model_state"], source_vocab, target_vocab,
            alpha=float(alpha), ridge=args.ridge,
        )
        sweep[str(alpha)] = evaluate_state(state, tokenized_ids)

    grafted_state, report = graft_state_dicts(
        source_ckpt["model_state"], target_ckpt["model_state"], source_vocab, target_vocab,
        alpha=args.alpha, ridge=args.ridge,
    )
    grafted_loss = evaluate_state(grafted_state, tokenized_ids)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    saved = dict(target_ckpt)
    saved["model_state"] = grafted_state
    saved["model_name"] = "RetirBas 2.5 Graft39"
    saved["model_version"] = "2.5-graft39"
    saved["graft"] = report.to_dict()
    saved["graft"]["baseline_val_loss"] = baseline_loss
    saved["graft"]["grafted_val_loss"] = grafted_loss
    torch.save(saved, out / "best.pt")
    (out / "graft_report.json").write_text(
        json.dumps({**report.to_dict(), "baseline_val_loss": baseline_loss, "grafted_val_loss": grafted_loss,
                    "sweep_val_loss": sweep}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"grafted {len(report.grafted_tensors)} target tensors; shared tokens {report.shared_tokens}")
    print(f"bridge shape {report.bridge_shape}; embedding alignment relative error {report.embedding_alignment_error:.4f}")
    print(f"raw validation loss: base {baseline_loss:.6f} -> graft {grafted_loss:.6f} (alpha={args.alpha})")
    if args.sweep:
        for alpha, loss in sweep.items():
            print(f"  sweep alpha={alpha}: val={loss:.6f}")
    print("saved", out / "best.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
