"""8-model seed ensemble of the RetirBas 1.6 variant (RMSNorm + 3 MTP heads).

RetirBas 1.6 is the seed-50 KD result.  We train 7 more independent seeds
(51..57) with the same initialization and the same RetirBas 0.8 teacher:
RMSNorm+MTP3 student converted to vocab266 + KD from 0.8.  Then we evaluate
prefix ensembles (average softmax probabilities) on validation and test.

Run from project root:
    python experiments/seed_ensemble_16.py
Outputs:
    runs/seed_ensemble_16/results.json
    runs/seed_ensemble_16/seed-{51..57}/best.pt, results.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

from ecra import evaluate, load_model_from_checkpoint, make_windows, split_contiguous
from experiments.seed_ensemble_115 import ensemble_eval

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "saved_models" / "RetirBas-0.6"
BASE = ROOT / "saved_models" / "RetirBas-1.6" / "best.pt"
INIT = ROOT / "runs" / "arch_mtp_rmsnorm" / "seed42_vocab266_init.pt"
OUT = ROOT / "runs" / "seed_ensemble_16"
RESULTS = OUT / "results.json"
BASE_SEED = 50
NEW_SEEDS = (51, 52, 53, 54, 55, 56, 57)
BATCH_SIZE = 28
SEQ_LEN = 128


def save(results: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS.with_name(RESULTS.name + ".tmp")
    tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(RESULTS)


def run_seed(seed: int) -> None:
    out_dir = OUT / f"seed-{seed}"
    result_path = out_dir / "results.json"
    if result_path.is_file() and (out_dir / "best.pt").is_file():
        print(f"seed {seed}: already completed, skipping", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "experiments" / "distill_variant_mtp.py"),
        "--teacher", "0.8",
        "--init", str(INIT),
        "--out", str(out_dir),
        "--epochs", "60",
        "--lr", "3e-4",
        "--alpha", "0.8",
        "--weights", "1.0,0.5,0.25",
        "--patience", "15",
        "--min-lr-ratio", "0.1",
        "--seed", str(seed),
    ]
    print(f"=== seed {seed} ===", flush=True)
    started = time.time()
    # Let the child write directly to the console; calling check makes failures visible.
    subprocess.run(cmd, cwd=ROOT, env=os.environ.copy(), check=True)
    print(f"seed {seed}: finished in {time.time() - started:.1f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-train", action="store_true", help="only rebuild metrics from existing checkpoints")
    args = parser.parse_args()

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    tokenized_ids = json.loads((DATA / "tokenized_ids.json").read_text(encoding="utf-8"))
    _, val_ids, test_ids = split_contiguous(tokenized_ids, (0.8, 0.1, 0.1))
    val_windows = make_windows(val_ids, SEQ_LEN)
    test_windows = make_windows(test_ids, SEQ_LEN)

    # Checkpoint of RetirBas 1.6 itself (seed 50); do not alter it.
    base_model, base_ckpt = load_model_from_checkpoint(BASE, map_location="cpu")
    base_val = evaluate(base_model, val_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
    base_test = evaluate(base_model, test_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
    print(
        f"base seed {BASE_SEED}: val={base_val['loss']:.6f} test={base_test['loss']:.6f} "
        f"ppl={base_test['perplexity']:.4f} params={base_model.num_parameters()}",
        flush=True,
    )

    results = {
        "experiment": "seed_ensemble_16_eight_models",
        "description": "8 models of the RetirBas 1.6 variant: RMSNorm + 3 MTP heads, vocab266, KD from RetirBas 0.8",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "base": {"name": "RetirBas 1.6", "seed": BASE_SEED, "checkpoint": "saved_models/RetirBas-1.6/best.pt"},
        "new_seeds": list(NEW_SEEDS),
        "architecture": base_ckpt["model_config"],
        "arch_variant": base_ckpt.get("arch_variant"),
        "mtp_n_heads": base_ckpt.get("mtp_n_heads"),
        "mtp_loss_weights": base_ckpt.get("mtp_loss_weights"),
        "teacher": "RetirBas 0.8 (5-model ensemble)",
        "init": str(INIT.relative_to(ROOT)),
        "data": {"tokenizer": "RetirBas 0.8 / 0.6 (vocab266)", "val_windows": len(val_windows), "test_windows": len(test_windows)},
        "training_recipe": {"epochs": 60, "lr": 3e-4, "alpha": 0.8, "patience": 15, "min_lr_ratio": 0.1, "batch_size": BATCH_SIZE},
        "individual": {
            "50": {"name": "RetirBas 1.6", "val": base_val, "test": base_test, "best_val_loss": base_val["loss"], "epochs_run": 39, "best_epoch": 24}
        },
        "prefix_ensembles": [
            {"seeds": [BASE_SEED], "n_models": 1, "val_loss": base_val["loss"], "test_loss": base_test["loss"], "test_perplexity": base_test["perplexity"], "test_bits_per_token": base_test["bits_per_token"]}
        ],
        "elapsed_seconds": 0.0,
    }
    save(results)
    models = [base_model]

    for seed in NEW_SEEDS:
        run_seed(seed)
        out_dir = OUT / f"seed-{seed}"
        result_data = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
        model, _ = load_model_from_checkpoint(out_dir / "best.pt", map_location="cpu")
        model.eval()
        val = evaluate(model, val_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
        test = evaluate(model, test_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
        results["individual"][str(seed)] = {
            "name": f"RetirBas 1.6 seed {seed}",
            "seed": seed,
            "val": val,
            "test": test,
            "best_val_loss": result_data["best_val"]["loss"],
            "best_epoch": result_data["best_epoch"],
            "epochs_run": len(result_data["history"]),
            "training_seconds": result_data["elapsed_seconds"],
            "checkpoint": str((out_dir / "best.pt").relative_to(ROOT)),
            "init": result_data.get("init"),
        }
        models.append(model)
        ens_val = ensemble_eval(models, val_windows, batch_size=BATCH_SIZE)
        ens_test = ensemble_eval(models, test_windows, batch_size=BATCH_SIZE)
        results["prefix_ensembles"].append(
            {
                "seeds": [BASE_SEED] + list(NEW_SEEDS[: len(models) - 1]),
                "n_models": len(models),
                "val_loss": ens_val["loss"],
                "val_perplexity": ens_val["perplexity"],
                "test_loss": ens_test["loss"],
                "test_perplexity": ens_test["perplexity"],
                "test_bits_per_token": ens_test["bits_per_token"],
            }
        )
        results["elapsed_seconds"] = time.time() - started
        save(results)
        print(
            f"[ensemble n={len(models)}] val={ens_val['loss']:.6f} test={ens_test['loss']:.6f} "
            f"ppl={ens_test['perplexity']:.4f}",
            flush=True,
        )

    results["elapsed_seconds"] = time.time() - started
    results["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    save(results)
    print(f"saved: {RESULTS}", flush=True)
    for item in results["prefix_ensembles"]:
        print(
            f"n={item['n_models']} val={item['val_loss']:.6f} test={item['test_loss']:.6f} "
            f"ppl={item['test_perplexity']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
