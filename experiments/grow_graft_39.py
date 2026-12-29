"""Build progressive RetirBas Growth stages from trained 2.5 + blocks of 3.9.

Stage 0 is the untouched 2.5 checkpoint.  Each later stage inserts one full
d=384 block from 3.9 behind the 2.5 block.  The new block keeps its pretrained
weights; it is wrapped by trainable 96<->384 bridges and a zero-initialised
scalar gate.  At gate=0 every stage is exactly 2.5, so newly added parameters
cannot corrupt the raw model before calibration/training begins.

Example:
    python experiments/grow_graft_39.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ecra.graft import fit_latent_bridge, shared_token_pairs
from ecra.grow import ECRA_GrowGraft, teacher_block_state

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "saved_models" / "RetirBas-2.5"
TEACHER = ROOT / "saved_models" / "RetirBas-3.9"
DEFAULT_OUT = ROOT / "runs" / "grow_graft" / "v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-layers", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ridge", type=float, default=1e-3)
    args = parser.parse_args(argv)

    base_ckpt = torch.load(BASE / "best.pt", map_location="cpu", weights_only=True)
    teacher_ckpt = torch.load(TEACHER / "best.pt", map_location="cpu", weights_only=True)
    base_state = base_ckpt["model_state"]
    teacher_state = teacher_ckpt["model_state"]
    base_vocab = json.loads((BASE / "tokenizer.json").read_text(encoding="utf-8"))["vocab"]
    teacher_vocab = json.loads((TEACHER / "tokenizer.json").read_text(encoding="utf-8"))["vocab"]
    pairs = shared_token_pairs(teacher_vocab, base_vocab)
    r, r_pinv, relerr = fit_latent_bridge(
        teacher_state["emb.weight"], base_state["emb.weight"], pairs, ridge=args.ridge
    )

    cfg = dict(base_ckpt["model_config"])
    cfg["seq_len"] = 192  # grown model is allowed to see the long QA-v3 examples
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "mechanism": "Progressive Graft (full 3.9 blocks + 96<->384 bridges + zero gate)",
        "base": str(BASE),
        "teacher": str(TEACHER),
        "shared_tokens": len(pairs),
        "ridge": args.ridge,
        "bridge_shape": [int(r.shape[0]), int(r.shape[1])],
        "embedding_alignment_error": relerr,
        "stages": [],
    }
    prev_state = base_state
    specs: list[int] = []

    for stage_index, source_layer in enumerate(args.source_layers, start=1):
        specs.append(int(source_layer))
        model = ECRA_GrowGraft(
            vocab_size=int(cfg["vocab_size"]),
            d=int(cfg["d"]),
            n_layers=int(cfg["n_layers"]),
            dropout=float(cfg["dropout"]),
            seq_len=int(cfg["seq_len"]),
            kernel_sizes=tuple(cfg["kernel_sizes"]),
            dilations=tuple(cfg["dilations"]),
            pw_hidden_mult=int(cfg["pw_hidden_mult"]),
            swiglu=bool(cfg.get("swiglu", False)),
            graft_source_layers=specs,
        )
        # Preserve every earlier block/bridge/gate (including trained gates).
        model.load_state_dict(prev_state, strict=False)
        adapter = model.grafts[-1]
        adapter.up.weight.data.copy_(r_pinv.to(adapter.up.weight.dtype))
        adapter.down.weight.data.copy_(r.to(adapter.down.weight.dtype))
        adapter.block.load_state_dict(teacher_block_state(teacher_state, source_layer), strict=True)
        adapter.gate.data.zero_()
        model.eval()
        stage_dir = args.out / f"stage{stage_index}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        ckpt = dict(base_ckpt)
        ckpt.update(
            arch_variant="progressive_graft",
            model_config=cfg,
            model_state=model.state_dict(),
            graft_source_layers=list(specs),
            model_name=f"RetirBas Growth 2.5+3.9 (stage {stage_index})",
            model_version="2.5+graft39",
            graft_mechanism="progressive_graft",
        )
        torch.save(ckpt, stage_dir / "best.pt")
        n_parameters = int(model.num_parameters())
        report["stages"].append(
            {
                "stage": stage_index,
                "source_layer": int(source_layer),
                "source_layers": list(specs),
                "parameters": n_parameters,
                "added_parameters": n_parameters - (report["stages"][-1]["parameters"] if report["stages"] else int(sum(v.numel() for v in base_state.values()))),
                "gate_values": [float(g.gate.detach()) for g in model.grafts],
                "checkpoint": str(stage_dir / "best.pt"),
            }
        )
        prev_state = model.state_dict()
        print(f"stage {stage_index}: +block {source_layer}, params={n_parameters:,}, gates={[round(g.gate.item(), 3) for g in model.grafts]}")

    (args.out / "grow_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("report", args.out / "grow_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
