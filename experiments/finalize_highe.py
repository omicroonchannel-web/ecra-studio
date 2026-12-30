"""Recover the final HighE report from its saved best checkpoint.

HighE's training loop finished all 2844 steps and saved best.pt, but the
post-training residual-scale logger in ungvar_qa_strong.py assumed every block
had conv_scale/gru_scale.  HighE blocks store scales on two stages instead, so
that logger raised AttributeError before final test/generation evaluation.
The logger is fixed for future runs; this script reproduces only the final
evaluation stage from the already-trained checkpoint (no re-training).

Usage:
    python experiments/finalize_highe.py --skip-generation
    python experiments/finalize_highe.py            # + generation / F1 / EM
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from ecra import evaluate, make_windows, split_contiguous
from ecra.bpe import BPETokenizer
from ecra.training import load_model_from_checkpoint
from experiments.ungvar_qa_sft import build_items, evaluate_answer_loss, evaluate_generation, load_records

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "highe" / "highe_v1"
QA_FILES = {
    "qa_v1": ROOT / "ungvar_qa" / "ungvar_qa_v1.jsonl",
    "qa_v2": ROOT / "ungvar_qa_v2" / "ungvar_qa_v2.jsonl",
    "qa_v3_detailed": ROOT / "ungvar_qa_v3_detailed" / "ungvar_qa_v3_detailed.jsonl",
    "qa_v4_simple": ROOT / "ungvar_qa_v4_simple" / "ungvar_qa_v4_simple.jsonl",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "best.pt")
    parser.add_argument("--out", type=Path, default=RUN)
    parser.add_argument("--skip-generation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, checkpoint = load_model_from_checkpoint(args.checkpoint)
    model.eval()
    tokenizer = BPETokenizer.from_dict(json.loads((ROOT / "saved_models" / "RetirBas-2.0" / "tokenizer.json").read_text(encoding="utf-8")))
    splits = {
        name: build_items(load_records(path), tokenizer)
        for name, path in QA_FILES.items()
    }
    qa_val = {name: [x for x in items if x["split"] == "validation"] for name, items in splits.items()}
    qa_test = {name: [x for x in items if x["split"] == "test"] for name, items in splits.items()}
    qa_train_count = sum(1 for items in splits.values() for x in items if x["split"] == "train")
    raw_ids = json.loads((ROOT / "saved_models" / "RetirBas-2.0" / "tokenized_ids.json").read_text(encoding="utf-8"))
    _, raw_val_ids, raw_test_ids = split_contiguous(raw_ids, (0.8, 0.1, 0.1))
    raw_val = make_windows(raw_val_ids, 128)
    raw_test = make_windows(raw_test_ids, 128)

    started = time.time()
    final_metrics = {
        "qa_val": {name: evaluate_answer_loss(model, items, 32, torch.device("cpu")) for name, items in qa_val.items()},
        "qa_test": {name: evaluate_answer_loss(model, items, 32, torch.device("cpu")) for name, items in qa_test.items()},
        "raw_val": evaluate(model, raw_val, batch_size=8, device="cpu").to_dict(),
        "raw_test": evaluate(model, raw_test, batch_size=8, device="cpu").to_dict(),
    }
    print("final losses done", round(time.time() - started, 1), flush=True)
    generation = {}
    if not args.skip_generation:
        for split_name, groups in (("val", qa_val), ("test", qa_test)):
            for name, items in groups.items():
                budget = 80 if name == "qa_v3_detailed" else 24
                print(f"generation {name} {split_name} ({len(items)}), max_new={budget}...", flush=True)
                generation[f"{name}_{split_name}"] = evaluate_generation(model, items, tokenizer, budget)

    conv_scales = {}
    for index, block in enumerate(model.blocks):
        for stage_index, stage in enumerate(block.stages):
            conv_scales[f"block_{index}_stage_{stage_index}"] = {
                "conv_mean": float(stage.conv_scale.detach().mean()),
                "conv_min": float(stage.conv_scale.detach().min()),
                "conv_max": float(stage.conv_scale.detach().max()),
            }
    steps_per_epoch = math.ceil(qa_train_count / int(checkpoint["train_config"]["qa_batch_size"]))
    results = {
        "experiment": "highe_extreme_conv",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model_config": model.config.__dict__,
        "highe": getattr(model, "highe", None),
        "mtp_n_heads": model.n_heads,
        "mtp_loss_weights": [1.0, 0.5, 0.25, 0.125],
        "parameter_count": model.num_parameters(),
        "conv_scale_summary": conv_scales,
        "checkpoint": str(args.checkpoint.relative_to(ROOT)) if args.checkpoint.is_absolute() else str(args.checkpoint),
        "training": {
            "config": checkpoint.get("train_config"),
            "steps_per_epoch": steps_per_epoch,
            "total_steps": steps_per_epoch * int(checkpoint.get("train_config", {}).get("epochs", 12)),
            "step": checkpoint.get("step"),
            "best_step": checkpoint.get("step"),
            "best_epoch": int(checkpoint.get("epoch", 0)) + 1,
            "stopped_early": False,
            "recovered_from_post_training_crash": True,
            "best_eval": {
                "qa": {
                    "qa_v1": {"loss": checkpoint.get("val_qa_v1_loss")},
                    "qa_v2": {"loss": checkpoint.get("val_qa_v2_loss")},
                    "qa_v3_detailed": {"loss": checkpoint.get("val_qa_v3_detailed_loss")},
                    "qa_v4_simple": {"loss": checkpoint.get("val_qa_v4_simple_loss")},
                },
                "raw": {"loss": checkpoint.get("val_raw_loss")},
                "qa_mean_loss": checkpoint.get("val_loss"),
                "selection_loss": checkpoint.get("val_selection_loss"),
            },
            "history": [],
        },
        "final_metrics": final_metrics,
        "generation": generation,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for key, gen in generation.items():
            for row in gen.get("_predictions", []):
                handle.write(json.dumps({**row, "set": key}, ensure_ascii=False) + "\n")
            gen.pop("_predictions", None)
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "tokenizer.json").write_text(json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("final_metrics", json.dumps({
        "qa_val": {k: round(v["loss"], 5) for k, v in final_metrics["qa_val"].items()},
        "qa_test": {k: round(v["loss"], 5) for k, v in final_metrics["qa_test"].items()},
        "raw_val": round(final_metrics["raw_val"]["loss"], 5),
        "raw_test": round(final_metrics["raw_test"]["loss"], 5),
    }), flush=True)
    for key, gen in generation.items():
        print(f"{key}: EM={gen['exact_match']:.4f} F1={gen['token_f1']:.4f} n={gen['n']}", flush=True)
    print("saved", args.out / "results.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
