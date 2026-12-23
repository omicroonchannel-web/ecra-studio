"""Try EMA (several decays) and SWA on the RetirBas 0.6 recipe.

The training dynamics are exactly the RetirBas 0.6 model/data/tokenizer,
except the cosine horizon is shortened to 320 epochs so the LR actually
anneals, and the evaluation is done once per epoch (eval_every=None).

Without changing the model architecture, for every epoch we also evaluate:
  * EMA of weights with decays 0.995, 0.998 and 0.999;
  * SWA = equal-weight average of the last 3/5/10/20/40/80 epoch checkpoints
    (the full SWA window starts at 75% of training).

Run from the project root:
    python experiments/ema_swa.py
Results:
    runs/experiments/ema_swa_retirbas06.json
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from ecra import (
    ECRA,
    ECRAConfig,
    TrainConfig,
    evaluate,
    make_windows,
    split_contiguous,
    train_ecra,
)
from ecra.training import load_model_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "saved_models" / "RetirBas-0.6"
OUT = ROOT / "runs" / "experiments" / "ema_swa_retirbas06.json"

EPOCHS = 320
BATCH_SIZE = 38
SEQ_LEN = 128
SEED = 42
EMA_DECAYS = (0.995, 0.998, 0.999)
SWA_FRACTIONS = (3, 5, 10, 20, 40, 80)


def param_values(model: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in model.parameters()]


def load_values(model: torch.nn.Module, values: list[torch.Tensor]) -> None:
    params = list(model.parameters())
    if len(params) != len(values):
        raise ValueError("parameter count mismatch while loading averaged weights")
    with torch.no_grad():
        for param, value in zip(params, values):
            param.copy_(value)


def evaluate_weights(eval_model, values, windows) -> dict:
    load_values(eval_model, values)
    metrics = evaluate(eval_model, windows, batch_size=BATCH_SIZE, device="cpu")
    return metrics.to_dict()


def main() -> int:
    started = time.time()
    tokenized_ids = json.loads((SOURCE / "tokenized_ids.json").read_text(encoding="utf-8"))
    train_ids, val_ids, test_ids = split_contiguous(tokenized_ids, (0.8, 0.1, 0.1))
    train_windows = make_windows(train_ids, SEQ_LEN)
    val_windows = make_windows(val_ids, SEQ_LEN)
    test_windows = make_windows(test_ids, SEQ_LEN)
    print(
        f"data: ids={len(tokenized_ids)} windows train/val/test="
        f"{len(train_windows)}/{len(val_windows)}/{len(test_windows)}",
        flush=True,
    )

    # Load the exact RetirBas 0.6 architecture and tokenizer metadata.
    _, checkpoint = load_model_from_checkpoint(SOURCE / "best.pt", map_location="cpu")
    torch.manual_seed(SEED)                    # same order as the Studio runner
    model = ECRA(**dict(checkpoint["model_config"]))
    print(
        "model:", f"d={model.config.d} layers={model.config.n_layers} "
        f"dropout={model.config.dropout} params={model.num_parameters()}",
        flush=True,
    )

    train_config = TrainConfig(
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=3e-4,
        weight_decay=0.01,
        grad_clip=1.0,
        warmup_steps=100,
        min_lr_ratio=0.05,
        label_smoothing=0.0,
        eval_every=None,          # validate at the end of every epoch
        patience=10000,          # let the corrected cosine / SWA window finish
        min_delta=1e-4,
        seed=SEED,
    )

    params = list(model.parameters())
    initial = [p.detach().clone() for p in params]

    ema_shadows = {decay: [t.clone() for t in initial] for decay in EMA_DECAYS}
    ema_best = {
        decay: {"val_loss": float("inf"), "step": None, "epoch": None, "weights": None}
        for decay in EMA_DECAYS
    }
    ema_history = {decay: [] for decay in EMA_DECAYS}
    swa_start_epoch = int(EPOCHS * 0.75)       # zero-based epoch index (240)
    swa_snapshots: dict[int, list[torch.Tensor]] = {}
    eval_model = copy.deepcopy(model)

    def on_step(record: dict) -> None:
        # train_ecra calls on_step after optimizer.step(), so params are updated.
        with torch.no_grad():
            for decay in EMA_DECAYS:
                shadow = ema_shadows[decay]
                for ema_value, param in zip(shadow, params):
                    ema_value.mul_(decay).add_(param.detach(), alpha=1.0 - decay)

    def on_eval(record: dict) -> None:
        step = int(record["step"])
        epoch = int(record["epoch"])
        for decay in EMA_DECAYS:
            metrics = evaluate_weights(eval_model, ema_shadows[decay], val_windows)
            ema_history[decay].append(
                {
                    "epoch": epoch,
                    "step": step,
                    "val_loss": float(metrics["loss"]),
                    "val_perplexity": float(metrics["perplexity"]),
                }
            )
            if metrics["loss"] < ema_best[decay]["val_loss"]:
                ema_best[decay] = {
                    "val_loss": float(metrics["loss"]),
                    "step": step,
                    "epoch": epoch,
                    "weights": [w.detach().clone() for w in ema_shadows[decay]],
                }
        if epoch >= swa_start_epoch:
            swa_snapshots[epoch] = param_values(model)
        if epoch == 0 or (epoch + 1) % 10 == 0 or record.get("improved"):
            print(
                f"[eval] ep={epoch + 1:3d} step={step:4d} raw={record['val_loss']:.5f} "
                f"ema995={ema_history[0.995][-1]['val_loss']:.5f} "
                f"ema998={ema_history[0.998][-1]['val_loss']:.5f} "
                f"ema999={ema_history[0.999][-1]['val_loss']:.5f}",
                flush=True,
            )

    print(f"training: epochs={EPOCHS} batch={BATCH_SIZE} steps/epoch=6", flush=True)
    history = train_ecra(
        model,
        train_windows,
        val_windows,
        train_config,
        on_eval=on_eval,
        on_step=on_step,
        device="cpu",
    )
    elapsed = time.time() - started
    raw_best_record = min(history.history, key=lambda r: (r["val_loss"], r["step"]))
    raw_test = evaluate(model, test_windows, batch_size=BATCH_SIZE, device="cpu").to_dict()
    print(
        f"raw: best_val={history.best_val_loss:.5f} at step={history.best_step} "
        f"test_loss={raw_test['loss']:.5f} test_ppl={raw_test['perplexity']:.3f}",
        flush=True,
    )

    ema_results = {}
    for decay in EMA_DECAYS:
        best = ema_best[decay]
        test = evaluate_weights(eval_model, best["weights"], test_windows)
        ema_results[str(decay)] = {
            "best_val_loss": best["val_loss"],
            "best_step": best["step"],
            "best_epoch": (best["epoch"] + 1) if best["epoch"] is not None else None,
            "test": test,
            "history": ema_history[decay],
        }
        print(
            f"EMA {decay}: best_val={best['val_loss']:.5f} at step={best['step']} "
            f"test_loss={test['loss']:.5f} test_ppl={test['perplexity']:.3f}",
            flush=True,
        )

    # SWA: average the last K epoch checkpoints; compare a few window lengths.
    swa_snapshots_list = [swa_snapshots[e] for e in sorted(swa_snapshots)]
    swa_results = []
    for k in SWA_FRACTIONS:
        if len(swa_snapshots_list) < k:
            continue
        chosen_epochs = sorted(swa_snapshots)[-k:]
        averages = []
        for index in range(len(params)):
            stack = torch.stack([snap[index] for snap in swa_snapshots_list[-k:]])
            averages.append(stack.mean(dim=0))
        val_metrics = evaluate_weights(eval_model, averages, val_windows)
        test_metrics = evaluate_weights(eval_model, averages, test_windows)
        swa_results.append(
            {
                "last_epochs": k,
                "from_epoch": chosen_epochs[0] + 1,
                "to_epoch": chosen_epochs[-1] + 1,
                "val": val_metrics,
                "test": test_metrics,
            }
        )
        print(
            f"SWA last {k:2d} epochs ({chosen_epochs[0]+1}-{chosen_epochs[-1]+1}): "
            f"val={val_metrics['loss']:.5f} test_loss={test_metrics['loss']:.5f} "
            f"test_ppl={test_metrics['perplexity']:.3f}",
            flush=True,
        )

    best_ema = min(ema_results.items(), key=lambda kv: kv[1]["best_val_loss"])
    best_swa = min(swa_results, key=lambda r: r["val"]["loss"])
    result = {
        "experiment": "ema_swa_retirbas06_schedule320",
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_checkpoint": str(SOURCE.relative_to(ROOT)),
        "model_config": asdict(model.config),
        "train_config": asdict(train_config),
        "tokenization": {
            "ids": len(tokenized_ids),
            "train_windows": len(train_windows),
            "val_windows": len(val_windows),
            "test_windows": len(test_windows),
        },
        "elapsed_seconds": elapsed,
        "raw": {
            "best_val_loss": history.best_val_loss,
            "best_step": history.best_step,
            "best_epoch": raw_best_record["epoch"] + 1,
            "epochs_run": history.epochs_run,
            "steps": history.steps,
            "stopped_early": history.stopped_early,
            "test": raw_test,
            "history": history.history,
        },
        "ema": ema_results,
        "swa": swa_results,
        "best_ema": {"decay": best_ema[0], "best_val_loss": best_ema[1]["best_val_loss"], "test": best_ema[1]["test"]},
        "best_swa": best_swa,
        "baseline_retirbas_0_6": {
            "best_val_loss": 3.3477957589285716,
            "best_step": 1560,
            "epochs_run": 274,
            "test_loss": 3.151258436445444,
            "test_perplexity": 23.365450021080978,
            "test_bits_per_token": 4.546304918819351,
            "parameters": 60099,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT}", flush=True)
    print(
        f"DONE elapsed={elapsed:.1f}s best_ema={best_ema[0]} val={best_ema[1]['best_val_loss']:.5f} "
        f"test={best_ema[1]['test']['loss']:.5f}; best_swa_last={best_swa['last_epochs']} "
        f"val={best_swa['val']['loss']:.5f} test={best_swa['test']['loss']:.5f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
