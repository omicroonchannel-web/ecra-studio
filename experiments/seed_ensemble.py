"""4 + 1 seed ensemble experiment on top of RetirBas 0.6.

Baseline (the "+1") is RetirBas 0.6 = seed 42, already trained.
We train 4 new independent models with seeds 43, 44, 45, 46 using exactly the
RetirBas 0.6 recipe, then evaluate every prefix ensemble (probability averaging)
on validation and test.  No architecture or training-recipe changes are made.

Run from project root:
    python experiments/seed_ensemble.py
Outputs:
    runs/seed_ensemble/results.json
    runs/seed_ensemble/seed-{43,44,45,46}-best.pt
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F

from ecra import (
    ECRA,
    TrainConfig,
    evaluate,
    make_windows,
    pad_batch,
    split_contiguous,
    train_ecra,
)
from ecra.training import load_model_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "saved_models" / "RetirBas-0.6"
OUT_DIR = ROOT / "runs" / "seed_ensemble"
OUT_JSON = OUT_DIR / "results.json"

BASE_SEED = 42
NEW_SEEDS = (43, 44, 45, 46)
BATCH_SIZE = 38
SEQ_LEN = 128
EPOCHS = 560
PATIENCE = 15


def ensemble_eval(models, windows, batch_size: int = BATCH_SIZE) -> dict:
    """Probability-averaged ensemble NLL / perplexity / bits-per-token."""
    data = [list(w) for w in windows]
    for model in models:
        model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            tokens, lengths = pad_batch(data[start : start + batch_size])
            tokens = tokens.to("cpu")
            time_steps = tokens.size(1)
            probability_sum = None
            for model in models:
                logits, _ = model(tokens)
                probs = F.softmax(logits[:, :-1].float(), dim=-1)
                probability_sum = probs if probability_sum is None else probability_sum + probs
            mean_probs = probability_sum / len(models)
            log_mean_probs = torch.log(mean_probs.clamp_min(1e-12))
            targets = tokens[:, 1:]
            positions = torch.arange(1, time_steps).unsqueeze(0)
            mask = positions < lengths.unsqueeze(1)  # [B, T-1] valid next-token targets
            nll = -log_mean_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[mask].sum()
            total_nll += float(nll.item())
            total_tokens += int(mask.sum().item())
    if total_tokens == 0:
        raise ValueError("no valid targets")
    mean = total_nll / total_tokens
    return {
        "loss": mean,
        "perplexity": math.exp(mean),
        "bits_per_token": mean / math.log(2.0),
        "tokens": total_tokens,
    }


def save_result(result: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenized_ids = json.loads((SOURCE / "tokenized_ids.json").read_text(encoding="utf-8"))
    tokenizer_data = json.loads((SOURCE / "tokenizer.json").read_text(encoding="utf-8"))
    snapshot = json.loads((SOURCE / "snapshot.json").read_text(encoding="utf-8"))
    check_cfg = snapshot["config"]
    train_values = {k: check_cfg[k] for k in (
        "epochs", "batch_size", "lr", "warmup_steps", "eval_every", "patience", "seed"
    )}
    print("baseline snapshot config:", train_values, flush=True)
    assert check_cfg["d"] == 64 and check_cfg["layers"] == 1 and check_cfg["dropout"] == 0.15
    assert check_cfg["epochs"] == EPOCHS and check_cfg["batch_size"] == BATCH_SIZE
    assert check_cfg["patience"] == PATIENCE

    train_ids, val_ids, test_ids = split_contiguous(tokenized_ids, (0.8, 0.1, 0.1))
    train_windows = make_windows(train_ids, SEQ_LEN)
    val_windows = make_windows(val_ids, SEQ_LEN)
    test_windows = make_windows(test_ids, SEQ_LEN)
    print(
        f"data: ids={len(tokenized_ids)} windows={len(train_windows)}/{len(val_windows)}/{len(test_windows)}",
        flush=True,
    )

    base_model, baseline_checkpoint = load_model_from_checkpoint(SOURCE / "best.pt", map_location="cpu")
    base_val = evaluate(base_model, val_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
    base_test = evaluate(base_model, test_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
    single_val = ensemble_eval([base_model], val_windows)
    if abs(single_val["loss"] - base_val["loss"]) > 1e-4:
        raise RuntimeError("ensemble evaluator does not match evaluate() for a single model")
    print(
        f"[seed 42 baseline] val={base_val['loss']:.6f} test={base_test['loss']:.6f} "
        f"ppl={base_test['perplexity']:.4f}",
        flush=True,
    )

    result = {
        "experiment": "seed_ensemble_4_plus_1_retirbas06",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "baseline": "RetirBas 0.6 (seed 42)",
        "new_seeds": list(NEW_SEEDS),
        "architecture": asdict(base_model.config),
        "training": train_values,
        "data": {
            "ids": len(tokenized_ids),
            "train_windows": len(train_windows),
            "val_windows": len(val_windows),
            "test_windows": len(test_windows),
        },
        "individual": {
            "42": {"val": base_val, "test": base_test, "best_val_loss": base_val["loss"],
                   "best_step": snapshot["training"]["best_step"],
                   "epochs_run": snapshot["training"]["epochs_run"]}
        },
        "prefix_ensembles": [
            {"seeds": [42], "n_models": 1, "val_loss": single_val["loss"],
             "test_loss": base_test["loss"], "test_perplexity": base_test["perplexity"]}
        ],
        "elapsed_seconds": 0.0,
    }
    save_result(result)
    models = [base_model]

    for seed in NEW_SEEDS:
        seed_started = time.time()
        torch.manual_seed(seed)  # same order as the Studio training runner
        model = ECRA(**dict(baseline_checkpoint["model_config"]))
        config = TrainConfig(
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            lr=3e-4,
            weight_decay=0.01,
            grad_clip=1.0,
            warmup_steps=100,
            min_lr_ratio=0.05,
            label_smoothing=0.0,
            eval_every=100,
            patience=PATIENCE,
            min_delta=1e-4,
            seed=seed,
        )

        def on_eval(record: dict, _seed: int = seed) -> None:
            if record.get("improved") or record["epoch"] == 0 or (record["epoch"] + 1) % 20 == 0:
                print(
                    f"[seed {_seed}] ep={record['epoch'] + 1:3d} step={record['step']:4d} "
                    f"val={record['val_loss']:.5f} train={record['train_loss']:.5f} "
                    f"lr={record['lr']:.3e} improved={record['improved']}",
                    flush=True,
                )

        print(f"=== training seed {seed} ===", flush=True)
        checkpoint_path = OUT_DIR / f"seed-{seed}-best.pt"
        history = train_ecra(
            model,
            train_windows,
            val_windows,
            config,
            checkpoint_path=checkpoint_path,
            checkpoint_extra={"tokenizer": tokenizer_data, "train_config": asdict(config)},
            on_eval=on_eval,
            device="cpu",
        )
        val = evaluate(model, val_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
        test = evaluate(model, test_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
        elapsed_seed = time.time() - seed_started
        print(
            f"[seed {seed} DONE] best_val={history.best_val_loss:.6f} best_step={history.best_step} "
            f"epochs={history.epochs_run} steps={history.steps} stopped_early={history.stopped_early} "
            f"test_loss={test['loss']:.6f} test_ppl={test['perplexity']:.4f} elapsed={elapsed_seed:.1f}s",
            flush=True,
        )
        result["individual"][str(seed)] = {
            "val": val,
            "test": test,
            "best_val_loss": history.best_val_loss,
            "best_step": history.best_step,
            "epochs_run": history.epochs_run,
            "steps": history.steps,
            "stopped_early": history.stopped_early,
            "training_seconds": elapsed_seed,
            "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        }
        models.append(model)
        ensemble_val = ensemble_eval(models, val_windows)
        ensemble_test = ensemble_eval(models, test_windows)
        result["prefix_ensembles"].append(
            {
                "seeds": [42] + list(NEW_SEEDS[: len(models) - 1]),
                "n_models": len(models),
                "val_loss": ensemble_val["loss"],
                "val_perplexity": ensemble_val["perplexity"],
                "test_loss": ensemble_test["loss"],
                "test_perplexity": ensemble_test["perplexity"],
                "test_bits_per_token": ensemble_test["bits_per_token"],
            }
        )
        result["elapsed_seconds"] = time.time() - started
        save_result(result)
        print(
            f"[ensemble n={len(models)}] val={ensemble_val['loss']:.6f} "
            f"test={ensemble_test['loss']:.6f} ppl={ensemble_test['perplexity']:.4f}",
            flush=True,
        )

    result["elapsed_seconds"] = time.time() - started
    result["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    save_result(result)
    print(f"saved: {OUT_JSON}", flush=True)
    for item in result["prefix_ensembles"]:
        print(
            f"n={item['n_models']} seeds={item['seeds']} val={item['val_loss']:.6f} "
            f"test={item['test_loss']:.6f} ppl={item['test_perplexity']:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
