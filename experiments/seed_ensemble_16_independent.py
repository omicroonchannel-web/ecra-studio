"""Train seven independently initialized RetirBas 1.6 variants and ensemble them.

Existing RetirBas 1.6 = seed 50, from hard variant seed 42 + KD(0.8).
For seeds 43..49 we:
  1. train RMSNorm+MTP3 from scratch (hard labels, same recipe, new init seed);
  2. convert weights from vocab265 to vocab266;
  3. distil from RetirBas 0.8 ensemble (KD seed 51..57, same recipe as 1.6);
  4. evaluate the 8-model ensemble: RetirBas 1.6 + 7 independent children.

The expensive stages use two parallel workers to fit 4 CPU cores.
A checkpoint directory is reused when its results.json already exists, so the
script can be resumed after interruption.

Run from project root:
    python experiments/seed_ensemble_16_independent.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from ecra import evaluate, load_model_from_checkpoint, make_windows, split_contiguous
from experiments.convert_variant_vocab import convert
from experiments.seed_ensemble_115 import ensemble_eval

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "saved_models" / "RetirBas-0.6"
BASE = ROOT / "saved_models" / "RetirBas-1.6" / "best.pt"
HARD_ROOT = ROOT / "runs" / "arch_mtp_rmsnorm_independent"
KD_ROOT = ROOT / "runs" / "seed_ensemble_16_independent"
OUT_JSON = KD_ROOT / "results.json"
BASE_SEED = 50
PAIRS = [(43, 51), (44, 52), (45, 53), (46, 54), (47, 55), (48, 56), (49, 57)]
BATCH = 28
SEQ_LEN = 128
_print_lock = threading.Lock()


def say(message: str) -> None:
    with _print_lock:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_logged(cmd: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        for attempt in range(2):
            log.write(f"\n===== {datetime.now().astimezone().isoformat()} attempt {attempt + 1} =====\n")
            log.write(" ".join(cmd) + "\n")
            log.flush()
            try:
                result = subprocess.run(cmd, cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
            except OSError as exc:
                log.write(f"OSError starting subprocess: {exc!r}\n")
                log.flush()
                if attempt == 0:
                    time.sleep(2)
                    continue
                raise
            if result.returncode == 0:
                return
            log.write(f"subprocess exited with code {result.returncode}\n")
            log.flush()
            if attempt == 0:
                time.sleep(2)
                continue
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n{tail}")


def train_one(hard_seed: int, kd_seed: int) -> dict:
    started = time.time()
    hard_dir = HARD_ROOT / f"seed-{hard_seed}"
    hard_results = hard_dir / "results.json"
    hard_ckpt = hard_dir / "best.pt"
    hard_dir.mkdir(parents=True, exist_ok=True)
    if not (hard_results.is_file() and hard_ckpt.is_file()):
        say(f"hard seed {hard_seed}: training RMSNorm+MTP3 from scratch")
        run_logged(
            [sys.executable, "-u", "experiments/arch_mtp_rmsnorm.py", "--seed", str(hard_seed), "--out-dir", str(hard_dir)],
            hard_dir / "train.log",
        )
    hard_data = json.loads(hard_results.read_text(encoding="utf-8"))
    say(
        f"hard seed {hard_seed}: val={hard_data['best_val_loss']:.6f} "
        f"test={hard_data['test']['loss']:.6f} epochs={hard_data['epochs_run']}"
    )

    conv_path = hard_dir / "vocab266_init.pt"
    conv_results_path = hard_dir / "conversion.json"
    if not (conv_path.is_file() and conv_results_path.is_file()):
        say(f"hard seed {hard_seed}: converting weights vocab265 -> vocab266")
        conv_data = convert(hard_ckpt, conv_path)
        save_json(conv_results_path, conv_data)
    conv_data = json.loads(conv_results_path.read_text(encoding="utf-8"))
    say(
        f"hard seed {hard_seed}: converted init val={conv_data['val']['loss']:.6f} "
        f"test={conv_data['test']['loss']:.6f}"
    )

    kd_dir = KD_ROOT / f"seed-{kd_seed}"
    kd_results = kd_dir / "results.json"
    kd_ckpt = kd_dir / "best.pt"
    kd_dir.mkdir(parents=True, exist_ok=True)
    if not (kd_results.is_file() and kd_ckpt.is_file()):
        say(f"KD seed {kd_seed} (hard {hard_seed}): distilling from RetirBas 0.8")
        run_logged(
            [
                sys.executable, "-u", "experiments/distill_variant_mtp.py",
                "--teacher", "0.8",
                "--init", str(conv_path),
                "--out", str(kd_dir),
                "--epochs", "60", "--lr", "3e-4", "--alpha", "0.8",
                "--weights", "1.0,0.5,0.25", "--patience", "15",
                "--min-lr-ratio", "0.1", "--seed", str(kd_seed),
            ],
            kd_dir / "train.log",
        )
    kd_data = json.loads(kd_results.read_text(encoding="utf-8"))
    say(
        f"KD seed {kd_seed} DONE: val={kd_data['best_val']['loss']:.6f} "
        f"test={kd_data['final_test']['loss']:.6f} best_epoch={kd_data['best_epoch']} "
        f"elapsed={time.time() - started:.0f}s"
    )
    return {
        "hard_seed": hard_seed,
        "kd_seed": kd_seed,
        "hard": {
            "val_loss": hard_data["best_val_loss"],
            "test_loss": hard_data["test"]["loss"],
            "test_perplexity": hard_data["test"]["perplexity"],
            "best_step": hard_data["best_step"],
            "epochs_run": hard_data["epochs_run"],
            "stopped_early": hard_data["stopped_early"],
            "checkpoint": str(hard_ckpt.relative_to(ROOT)),
        },
        "converted_init": {
            "val": conv_data["val"],
            "test": conv_data["test"],
            "checkpoint": str(conv_path.relative_to(ROOT)),
        },
        "kd": {
            "name": f"RetirBas 1.6 seed {kd_seed}",
            "seed": kd_seed,
            "val": kd_data["best_val"],
            "test": kd_data["final_test"],
            "best_epoch": kd_data["best_epoch"],
            "epochs_run": len(kd_data["history"]),
            "training_seconds": kd_data["elapsed_seconds"],
            "checkpoint": str(kd_ckpt.relative_to(ROOT)),
        },
    }


def main() -> int:
    workers = int(os.environ.get("ECRA_ENSEMBLE_WORKERS", "2"))
    started = time.time()
    KD_ROOT.mkdir(parents=True, exist_ok=True)
    for hard_seed, kd_seed in PAIRS:
        (HARD_ROOT / f"seed-{hard_seed}").mkdir(parents=True, exist_ok=True)
        (KD_ROOT / f"seed-{kd_seed}").mkdir(parents=True, exist_ok=True)

    say(f"starting 7 independent RetirBas 1.6 trainings with {workers} workers")
    entries: dict[int, dict] = {}
    errors: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(train_one, h, k): (h, k) for h, k in PAIRS}
        for future in as_completed(futures):
            h, k = futures[future]
            try:
                entry = future.result()
            except Exception as exc:  # one failed seed must not discard completed seeds
                errors[k] = repr(exc)
                say(f"worker FAILED hard={h} kd={k}: {exc!r}")
                traceback.print_exc()
                continue
            entries[k] = entry
            say(f"worker finished hard={h} kd={k}")
    if errors:
        raise RuntimeError(f"{len(errors)} independent training(s) failed: {errors}")

    # Evaluate models in stable seed order: base 50, then KD seeds 51..57.
    tokenized_ids = json.loads((DATA / "tokenized_ids.json").read_text(encoding="utf-8"))
    _, val_ids, test_ids = split_contiguous(tokenized_ids, (0.8, 0.1, 0.1))
    val_windows = make_windows(val_ids, SEQ_LEN)
    test_windows = make_windows(test_ids, SEQ_LEN)
    base_model, base_ckpt = load_model_from_checkpoint(BASE, map_location="cpu")
    base_val = evaluate(base_model, val_windows, batch_size=BATCH, device="cpu").to_dict()
    base_test = evaluate(base_model, test_windows, batch_size=BATCH, device="cpu").to_dict()
    models = [base_model]
    prefix = [
        {
            "seeds": [BASE_SEED],
            "n_models": 1,
            "val_loss": base_val["loss"],
            "test_loss": base_test["loss"],
            "test_perplexity": base_test["perplexity"],
            "test_bits_per_token": base_test["bits_per_token"],
        }
    ]
    items = sorted(entries.values(), key=lambda x: x["kd_seed"])
    for entry in items:
        m, _ = load_model_from_checkpoint(ROOT / entry["kd"]["checkpoint"], map_location="cpu")
        m.eval()
        models.append(m)
        ev = ensemble_eval(models, val_windows, batch_size=BATCH)
        et = ensemble_eval(models, test_windows, batch_size=BATCH)
        prefix.append(
            {
                "seeds": [50] + [x["kd_seed"] for x in items[: len(models) - 1]],
                "n_models": len(models),
                "val_loss": ev["loss"],
                "val_perplexity": ev["perplexity"],
                "test_loss": et["loss"],
                "test_perplexity": et["perplexity"],
                "test_bits_per_token": et["bits_per_token"],
            }
        )
        say(
            f"[ensemble n={len(models)}] val={ev['loss']:.6f} test={et['loss']:.6f} "
            f"ppl={et['perplexity']:.4f}"
        )

    results = {
        "experiment": "seed_ensemble_16_independent_8_models",
        "description": "RetirBas 1.6 (hard seed42+KD50) + 7 independent hard-trained RMSNorm+MTP3 variants (hard 43..49 -> KD51..57)",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "base": {
            "name": "RetirBas 1.6", "hard_seed": 42, "kd_seed": 50,
            "checkpoint": "saved_models/RetirBas-1.6/best.pt",
            "val_loss": base_val["loss"], "test_loss": base_test["loss"],
            "test_perplexity": base_test["perplexity"],
        },
        "new_models": items,
        "architecture": base_ckpt["model_config"],
        "arch_variant": base_ckpt.get("arch_variant"),
        "mtp_n_heads": base_ckpt.get("mtp_n_heads"),
        "mtp_loss_weights": base_ckpt.get("mtp_loss_weights"),
        "teacher": "RetirBas 0.8 (5-model ensemble)",
        "data": {"tokenizer": "RetirBas 0.8 / 0.6 (vocab266)", "val_windows": len(val_windows), "test_windows": len(test_windows)},
        "prefix_ensembles": prefix,
        "elapsed_seconds": time.time() - started,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    save_json(OUT_JSON, results)
    say(f"saved {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
