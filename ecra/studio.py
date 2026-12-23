"""ECRA Studio: local web server for upload → BPE tokenization → ECRA training.

The server uses only the standard library plus the project's PyTorch stack::

    python serve_studio.py
    # or
    python -m ecra.studio --port 8765

It serves ``studio.html`` (vanilla HTML/CSS/JS, no external assets) and a small
JSON API:

* ``POST /api/jobs?...`` — raw request body is the uploaded text file; query
  parameters carry the filename, encoding and training options;
* ``GET  /api/jobs`` — recent job summaries;
* ``GET  /api/jobs/<id>`` — live job snapshot (tokenization and training);
* ``POST /api/jobs/<id>/cancel`` — cooperative cancellation;
* ``POST /api/jobs/<id>/continue`` — forced continuation from best.pt with a fresh LR cycle;
* ``POST /api/jobs/<id>/generate`` — generate text from the finished model;
* ``GET  /api/jobs/<id>/files/<name>`` — download tokenizer/checkpoint/metrics.

One training job runs at a time (CPU training is not made faster by racing
several models against each other).  Jobs live in server memory; artefacts
are written into the artifacts directory.
"""

from __future__ import annotations

import argparse
import codecs
import copy
import json
import math
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlparse

import torch

from .bpe import BPEStage, BPETokenizer
from .data import make_windows, split_contiguous
from .generate import generate
from .model import ECRA, ECRAConfig, expected_parameter_count
from .training import EvalMetrics, TrainConfig, evaluate, load_model_from_checkpoint, train_ecra

ACTIVE_STATUSES = {"queued", "tokenizing", "training"}
TERMINAL_STATUSES = {"done", "error", "cancelled"}
MAX_LOG_ENTRIES = 1000
MAX_SNAPSHOT_STEPS = 2500

WEB_DEFAULTS: dict[str, Any] = {
    "seq_len": "auto",
    "d": 32,
    "layers": 1,
    "dropout": 0.1,
    "epochs": 15,
    "batch_size": 32,
    "lr": 0.001,
    "warmup_steps": 10,
    "eval_every": 10,
    "patience": 5,
    "seed": 42,
    "stage1_min_freq": 60,
    "stage1_min_len": 2,
    "stage2_min_freq": 35,
    "stage2_min_len": 3,
}


class JobCancelled(Exception):
    """Raised from inside callbacks when the user requests cancellation."""


class JobBusy(RuntimeError):
    """Raised when another job is already running."""


class JobNotReady(RuntimeError):
    """Raised when generation is requested for a non-finished job."""


def _qget(params: dict[str, list[str]], name: str, default: Any = None) -> Any:
    values = params.get(name)
    if not values:
        return default
    value = values[0]
    return default if value == "" else value


def parse_config(params: dict[str, list[str]]) -> dict[str, Any]:
    """Parse and validate job options from query-string parameters."""

    def integer(name: str, default: int, low: int, high: int) -> int:
        raw = _qget(params, name)
        if raw is None:
            return default
        try:
            value = int(str(raw).strip())
        except (TypeError, ValueError):
            raise ValueError(f"Параметр {name} должен быть целым числом") from None
        if not low <= value <= high:
            raise ValueError(f"Параметр {name} должен быть в диапазоне {low}..{high}")
        return value

    def real(name: str, default: float, low: float, high: float, low_inclusive: bool = True) -> float:
        raw = _qget(params, name)
        if raw is None:
            return default
        try:
            value = float(str(raw).strip())
        except (TypeError, ValueError):
            raise ValueError(f"Параметр {name} должен быть числом") from None
        good_low = value >= low if low_inclusive else value > low
        if not (good_low and value <= high) or not math.isfinite(value):
            left = "[" if low_inclusive else "("
            raise ValueError(f"Параметр {name} должен быть в диапазоне {left}{low}; {high}]")
        return value

    raw_seq_len = _qget(params, "seq_len", "auto")
    if str(raw_seq_len).strip().lower() == "auto":
        seq_len: str | int = "auto"
    else:
        try:
            seq_len = int(str(raw_seq_len).strip())
        except (TypeError, ValueError):
            raise ValueError("seq_len должен быть 'auto' или целым числом") from None
        if not 2 <= seq_len <= 4096:
            raise ValueError("seq_len должен быть в диапазоне 2..4096 или 'auto'")

    raw_seed = _qget(params, "seed")
    if raw_seed is None:
        seed: Optional[int] = int(WEB_DEFAULTS["seed"])
    elif str(raw_seed).strip().lower() in {"", "none", "random"}:
        seed = None
    else:
        try:
            seed = int(str(raw_seed).strip())
        except (TypeError, ValueError):
            raise ValueError("seed должен быть целым числом или пустым (случайный)") from None
        if not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed должен быть в диапазоне 0..2^32-1")

    return {
        "seq_len": seq_len,
        "d": integer("d", int(WEB_DEFAULTS["d"]), 8, 256),
        "layers": integer("layers", int(WEB_DEFAULTS["layers"]), 1, 8),
        "dropout": real("dropout", float(WEB_DEFAULTS["dropout"]), 0.0, 0.9),
        "epochs": integer("epochs", int(WEB_DEFAULTS["epochs"]), 1, 2000),
        "batch_size": integer("batch_size", int(WEB_DEFAULTS["batch_size"]), 1, 512),
        "lr": real("lr", float(WEB_DEFAULTS["lr"]), 0.0, 0.1, low_inclusive=False),
        "warmup_steps": integer("warmup_steps", int(WEB_DEFAULTS["warmup_steps"]), 0, 1_000_000),
        "eval_every": integer("eval_every", int(WEB_DEFAULTS["eval_every"]), 0, 1_000_000),
        "patience": integer("patience", int(WEB_DEFAULTS["patience"]), 1, 100_000),
        "seed": seed,
        "stage1_min_freq": integer(
            "stage1_min_freq", int(WEB_DEFAULTS["stage1_min_freq"]), 1, 1_000_000_000
        ),
        "stage1_min_len": integer("stage1_min_len", int(WEB_DEFAULTS["stage1_min_len"]), 1, 128),
        "stage2_min_freq": integer(
            "stage2_min_freq", int(WEB_DEFAULTS["stage2_min_freq"]), 1, 1_000_000_000
        ),
        "stage2_min_len": integer("stage2_min_len", int(WEB_DEFAULTS["stage2_min_len"]), 1, 128),
    }


def choose_auto_seq_len(train_len: int, val_len: int, test_len: int) -> int:
    """Pick a window that fits all non-empty splits and does not exceed 128."""

    if train_len < 2 or val_len < 2:
        raise ValueError(
            "Слишком мало BPE-токенов для train/validation после сплита 80/10/10; "
            "загрузите текст побольше"
        )
    sizes = [train_len, val_len]
    if test_len >= 2:
        sizes.append(test_len)
    limit = min(min(sizes), 128)
    for candidate in (128, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2):
        if candidate <= limit:
            return candidate
    raise ValueError("Слишком мало BPE-токенов для окна даже длиной 2; загрузите текст побольше")


class Job:
    def __init__(
        self,
        job_id: str,
        filename: str,
        config: dict[str, Any],
        artifacts_dir: Path,
        device: str,
    ) -> None:
        self.id = job_id
        self.filename = filename
        self.parent_job_id: Optional[str] = None
        self.config = dict(config)
        self.artifacts_dir = Path(artifacts_dir)
        self.device = device
        self.lock = threading.RLock()
        self.gen_lock = threading.Lock()
        self.cancel_event = threading.Event()
        self.status = "queued"
        self.phase = "queued"
        self.error: Optional[str] = None
        self.created_at = time.time()
        self.started_at: Optional[float] = None
        self.finished_at: Optional[float] = None
        self.training_started_at: Optional[float] = None
        self.logs: list[dict[str, Any]] = []
        self.files: dict[str, Path] = {}
        self.model: Optional[ECRA] = None
        self.tokenizer: Optional[BPETokenizer] = None

        self.tokenization: dict[str, Any] = {
            "characters": 0,
            "char_alphabet": 0,
            "vocab_size": 0,
            "merges": 0,
            "tokens": 0,
            "chars_per_token": 0.0,
            "current_stage": None,
            "stages": [
                {
                    "stage": index,
                    "min_freq": int(config[f"stage{index}_min_freq"]),
                    "min_len": int(config[f"stage{index}_min_len"]),
                    "status": "pending",
                    "merges": 0,
                    "added_tokens": 0,
                    "vocab_before": None,
                    "vocab_after": None,
                    "last_merge": None,
                    "last_count": None,
                }
                for index in (1, 2)
            ],
            "splits": {},
            "preview_tokens": [],
        }
        self.training: dict[str, Any] = {
            "epoch": None,
            "epochs": int(config["epochs"]),
            "step": 0,
            "total_steps": 0,
            "steps": 0,
            "epochs_run": None,
            "train_loss": None,
            "val_loss": None,
            "best_val_loss": None,
            "best_step": None,
            "lr": None,
            "grad_norm": None,
            "parameters": None,
            "device": device,
            "history": [],
            "step_history": [],
            "test": None,
            "stopped_early": None,
            "elapsed_seconds": 0.0,
        }

    # ------------------------------------------------------------------ logs
    def log(self, level: str, text: str) -> None:
        with self.lock:
            self.logs.append({"time": time.time(), "level": level, "text": text})
            if len(self.logs) > MAX_LOG_ENTRIES:
                del self.logs[: len(self.logs) - MAX_LOG_ENTRIES]

    # --------------------------------------------------------------- artifacts
    def add_file(self, name: str, path: Path) -> None:
        with self.lock:
            self.files[name] = Path(path)

    def set_status(self, status: str, phase: Optional[str] = None) -> None:
        with self.lock:
            self.status = status
            self.phase = phase or status

    # -------------------------------------------------------------- BPE events
    def on_bpe_event(self, event: str, payload: dict[str, Any]) -> None:
        with self.lock:
            if event == "stage_start":
                index = int(payload["stage"])
                self.tokenization["current_stage"] = index
                stage = self.tokenization["stages"][index - 1]
                stage["status"] = "running"
                stage["vocab_before"] = int(payload["vocab"])
                stage["vocab_after"] = int(payload["vocab"])
            elif event == "merge":
                index = int(payload["stage"])
                stage = self.tokenization["stages"][index - 1]
                stage["status"] = "running"
                stage["merges"] = int(payload["stage_merges"])
                stage["added_tokens"] = int(payload["stage_added"])
                stage["vocab_after"] = int(payload["vocab"])
                stage["last_merge"] = payload["token"]
                stage["last_count"] = int(payload["count"])
                self.tokenization["vocab_size"] = int(payload["vocab"])
            elif event == "stage_end":
                index = int(payload["stage"])
                stage = self.tokenization["stages"][index - 1]
                stage["status"] = "done"
                stage["merges"] = int(payload["merges"])
                stage["added_tokens"] = int(payload["added_tokens"])
                stage["vocab_before"] = int(payload["vocab_before"])
                stage["vocab_after"] = int(payload["vocab_after"])
                self.tokenization["vocab_size"] = int(payload["vocab_after"])
                self.log(
                    "ok",
                    f"BPE-проход {index} (min_freq={payload['min_freq']}, "
                    f"min_len={payload['min_len']}) завершён: "
                    f"merges={payload['merges']}, добавлено={payload['added_tokens']}, "
                    f"словарь {payload['vocab_before']} → {payload['vocab_after']}",
                )

    # ------------------------------------------------------------- train events
    def on_step(self, record: dict[str, Any]) -> None:
        with self.lock:
            training = self.training
            training["epoch"] = int(record["epoch"])
            training["step"] = int(record["step"])
            training["train_loss"] = float(record["loss"])
            training["lr"] = float(record["lr"])
            training["grad_norm"] = record.get("grad_norm")
            training["step_history"].append(
                {
                    "step": int(record["step"]),
                    "epoch": int(record["epoch"]),
                    "loss": float(record["loss"]),
                    "lr": float(record["lr"]),
                }
            )

    def on_eval(self, record: dict[str, Any]) -> None:
        with self.lock:
            training = self.training
            training["history"].append(dict(record))
            training["val_loss"] = float(record["val_loss"])
            best = training["best_val_loss"]
            if best is None or float(record["val_loss"]) < best:
                training["best_val_loss"] = float(record["val_loss"])
                training["best_step"] = int(record["step"])
            self.log(
                "ok" if record.get("improved") else "info",
                f"валидация: эпоха {int(record['epoch']) + 1}, шаг {record['step']}: "
                f"train={self._fmt(record.get('train_loss'))}, "
                f"val={float(record['val_loss']):.4f}, "
                f"ppl={float(record['val_perplexity']):.2f}, "
                f"bits/token={float(record['val_bits_per_token']):.4f}, "
                f"lr={float(record['lr']):.3e}",
            )

    @staticmethod
    def _fmt(value: Any) -> str:
        return "n/a" if value is None else f"{float(value):.4f}"

    # ---------------------------------------------------------------- snapshot
    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            training = copy.deepcopy(self.training)
            step_history = training.get("step_history", [])
            downsampled = False
            if len(step_history) > MAX_SNAPSHOT_STEPS:
                stride = math.ceil(len(step_history) / MAX_SNAPSHOT_STEPS)
                reduced = step_history[::stride]
                if reduced[-1] != step_history[-1]:
                    reduced.append(step_history[-1])
                training["step_history"] = reduced
                downsampled = True
            now = time.time()
            elapsed = (self.finished_at or now) - (self.started_at or self.created_at)
            artifacts = []
            for name, path in self.files.items():
                try:
                    size = path.stat().st_size
                except OSError:
                    size = None
                artifacts.append(
                    {
                        "name": name,
                        "size": size,
                        "url": f"/api/jobs/{self.id}/files/{name}",
                    }
                )
            return {
                "id": self.id,
                "parent_job_id": self.parent_job_id,
                "filename": self.filename,
                "status": self.status,
                "phase": self.phase,
                "error": self.error,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_seconds": round(elapsed, 3),
                "device": self.device,
                "config": copy.deepcopy(self.config),
                "tokenization": copy.deepcopy(self.tokenization),
                "training": training,
                "step_history_downsampled": downsampled,
                "logs": copy.deepcopy(self.logs),
                "artifacts": artifacts,
            }


class StudioManager:
    def __init__(self, artifacts_dir: str | Path, max_upload_bytes: int = 25 * 1024 * 1024):
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = int(max_upload_bytes)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.RLock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._restore_saved_jobs()

    # ------------------------------------------------------------------ queries
    def get_job(self, job_id: str) -> Job:
        try:
            return self._jobs[job_id]
        except KeyError:
            raise KeyError(f"job {job_id!r} not found") from None

    def snapshot(self, job_id: str) -> dict[str, Any]:
        return self.get_job(job_id).snapshot()

    def list_summaries(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        result = []
        for job in jobs[:50]:
            with job.lock:
                result.append(
                    {
                        "id": job.id,
                        "filename": job.filename,
                        "status": job.status,
                        "created_at": job.created_at,
                        "elapsed_seconds": round(
                            (job.finished_at or time.time()) - (job.started_at or job.created_at), 2
                        ),
                    }
                )
        return result

    # ---------------------------------------------------------------- lifecycle
    def start_job(self, text: str, filename: str, config: dict[str, Any]) -> str:
        if not text:
            raise ValueError("Файл пуст")
        with self._lock:
            active = next((j for j in self._jobs.values() if j.status in ACTIVE_STATUSES), None)
            if active is not None:
                raise JobBusy(
                    "Уже идёт другая задача. Дождитесь её завершения или остановите её."
                )
            job_id = uuid.uuid4().hex[:12]
            job = Job(job_id, filename, config, self.artifacts_dir, self.device)
            self._jobs[job_id] = job
            thread = threading.Thread(
                target=self._run_job,
                args=(job, text),
                daemon=True,
                name=f"ecra-studio-{job_id}",
            )
        thread.start()
        return job_id

    def continue_job(self, job_id: str, payload: Optional[dict[str, Any]] = None) -> str:
        """Start a new, forced continuation from a terminal job's best checkpoint.

        The child reuses the source tokenizer/tokenized ids and starts from the
        source best.pt weights.  It gets a fresh cosine schedule (no warmup) and
        by default ignores early stopping until all requested extra epochs run.
        """

        payload = payload or {}
        source = self.get_job(job_id)
        with source.lock:
            if source.status in ACTIVE_STATUSES:
                raise JobBusy("Нельзя продолжить активную задачу — дождитесь остановки или завершения.")
            source_config = copy.deepcopy(source.config)
            source_best = source.training.get("best_val_loss")
            source_best_step = source.training.get("best_step")
            source_status = source.status
            source_tokenization = copy.deepcopy(source.tokenization)
            source_training = copy.deepcopy(source.training)
            paths = {
                name: source.files.get(name)
                for name in ("best.pt", "tokenizer.json", "tokenized_ids.json")
            }
        for name, path in paths.items():
            if path is None or not Path(path).is_file():
                raise JobNotReady(
                    f"Для продолжения нужен артефакт {name}; у задачи {job_id} его нет."
                )

        try:
            additional_epochs = int(payload.get("additional_epochs", 50))
        except (TypeError, ValueError):
            raise ValueError("additional_epochs должен быть целым числом") from None
        if not 1 <= additional_epochs <= 2000:
            raise ValueError("additional_epochs должен быть в диапазоне 1..2000")
        raw_lr = payload.get("lr", source_config.get("lr", 3e-4))
        try:
            lr = float(raw_lr)
        except (TypeError, ValueError):
            raise ValueError("lr должен быть числом") from None
        if not math.isfinite(lr) or not 0.0 < lr <= 0.1:
            raise ValueError("lr должен быть в диапазоне (0, 0.1]")
        force = payload.get("force", True)
        if isinstance(force, str):
            force = force.strip().lower() not in {"0", "false", "no", "off", ""}
        force = bool(force)

        with self._lock:
            active = next((j for j in self._jobs.values() if j.status in ACTIVE_STATUSES), None)
            if active is not None:
                raise JobBusy(
                    "Уже идёт другая задача. Дождитесь её завершения или остановите её."
                )
            new_id = uuid.uuid4().hex[:12]
            child_config = copy.deepcopy(source_config)
            child_config["epochs"] = additional_epochs
            child_config["lr"] = lr
            child_config["warmup_steps"] = 0
            if force:
                child_config["patience"] = 1_000_000_000
            job = Job(new_id, source.filename, child_config, self.artifacts_dir, self.device)
            job.parent_job_id = source.id
            job.status = "training"
            job.phase = "training"
            job.started_at = time.time()
            job.training["epochs"] = additional_epochs
            job.training["continuation"] = {
                "from_job_id": source.id,
                "source_status": source_status,
                "source_best_val_loss": source_best,
                "source_best_step": source_best_step,
                "additional_epochs": additional_epochs,
                "lr": lr,
                "warmup_steps": 0,
                "force": force,
                "patience": int(child_config["patience"]),
            }
            job.tokenization = source_tokenization
            # The new job owns copies of the tokenizer ids so it stays usable even
            # if the source job is deleted later.
            for name in ("tokenizer.json", "tokenized_ids.json"):
                dest = self.artifacts_dir / f"{job.id}-{name}"
                shutil.copyfile(paths[name], dest)
                job.add_file(name, dest)
            self._jobs[job.id] = job
            thread = threading.Thread(
                target=self._run_continuation,
                args=(job, source.id, force),
                daemon=True,
                name=f"ecra-studio-continue-{job.id}",
            )
        thread.start()
        return job.id

    def cancel(self, job_id: str) -> None:
        job = self.get_job(job_id)
        job.cancel_event.set()
        job.log("warn", "Запрошена остановка обучения…")

    def delete_job(self, job_id: str) -> None:
        """Remove a finished/cancelled job from history and delete its artefacts."""

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(f"job {job_id!r} not found")
            if job.status in ACTIVE_STATUSES:
                raise JobBusy("Нельзя удалить активную задачу: сначала остановите её")
            del self._jobs[job_id]
        for path in self.artifacts_dir.glob(f"{job_id}-*"):
            try:
                path.unlink()
            except OSError:
                traceback.print_exc()

    def _persist_snapshot(self, job: Job) -> None:
        """Save a finished job so the Studio history survives a server restart."""

        try:
            path = self.artifacts_dir / f"{job.id}-snapshot.json"
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(
                json.dumps(job.snapshot(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(tmp, path)
        except Exception:  # noqa: BLE001 - persistence must not break the job
            traceback.print_exc()

    def _restore_saved_jobs(self) -> None:
        for snapshot_path in sorted(self.artifacts_dir.glob("*-snapshot.json")):
            try:
                snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
                job_id = str(snapshot.get("id") or snapshot_path.name[: -len("-snapshot.json")])
                if job_id in self._jobs:
                    continue
                config = dict(snapshot["config"])
                job = Job(
                    job_id,
                    str(snapshot.get("filename", "corpus.txt")),
                    config,
                    self.artifacts_dir,
                    self.device,
                )
                job.created_at = float(snapshot.get("created_at") or time.time())
                job.parent_job_id = snapshot.get("parent_job_id")
                job.started_at = snapshot.get("started_at")
                job.finished_at = snapshot.get("finished_at")
                status = str(snapshot.get("status", "done"))
                if status in ACTIVE_STATUSES:
                    status = "cancelled"
                job.status = status
                job.phase = str(snapshot.get("phase", status))
                job.error = snapshot.get("error")
                job.device = self.device
                job.config = config
                job.tokenization = copy.deepcopy(snapshot.get("tokenization", job.tokenization))
                job.training = copy.deepcopy(snapshot.get("training", job.training))
                job.training["device"] = self.device
                job.logs = copy.deepcopy(snapshot.get("logs", []))
                for artifact in snapshot.get("artifacts", []):
                    name = artifact.get("name")
                    path = self.artifacts_dir / f"{job_id}-{name}"
                    if name and path.is_file():
                        job.files[name] = path
                tokenizer_path = job.files.get("tokenizer.json")
                if tokenizer_path is not None:
                    try:
                        job.tokenizer = BPETokenizer.from_dict(
                            json.loads(tokenizer_path.read_text(encoding="utf-8"))
                        )
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
                checkpoint_path = job.files.get("best.pt")
                if job.status == "done" and checkpoint_path is not None:
                    try:
                        model, _ = load_model_from_checkpoint(checkpoint_path, map_location="cpu")
                        job.model = model.to(self.device)
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
                self._jobs[job_id] = job
            except Exception:  # noqa: BLE001 - one bad snapshot must not stop the server
                traceback.print_exc()

    # ------------------------------------------------------------------ runner
    def _run_job(self, job: Job, text: str) -> None:
        cfg = job.config
        try:
            with job.lock:
                job.started_at = time.time()
                job.status = "tokenizing"
                job.phase = "tokenizing"
                job.tokenization["characters"] = len(text)
                job.tokenization["char_alphabet"] = len(set(text))
            job.log(
                "info",
                f"Файл «{job.filename}»: {len(text):,} символов, "
                f"уникальных символов: {len(set(text)):,}".replace(",", " "),
            )
            job.log(
                "info",
                f"BPE стартует с char-level: словарь = {len(set(text))} символов; "
                f"проход 1: min_freq={cfg['stage1_min_freq']}, min_len={cfg['stage1_min_len']}; "
                f"проход 2: min_freq={cfg['stage2_min_freq']}, min_len={cfg['stage2_min_len']}",
            )

            stages = (
                BPEStage(int(cfg["stage1_min_freq"]), int(cfg["stage1_min_len"])),
                BPEStage(int(cfg["stage2_min_freq"]), int(cfg["stage2_min_len"])),
            )

            def bpe_event(event: str, payload: dict[str, Any]) -> None:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                job.on_bpe_event(event, payload)

            tokenizer = BPETokenizer.train(text, stages=stages, on_event=bpe_event)
            with job.lock:
                job.tokenizer = tokenizer
                for stage_dict, stat in zip(job.tokenization["stages"], tokenizer.stage_stats):
                    stage_dict.update(
                        {
                            "status": "done",
                            "min_freq": int(stat["min_freq"]),
                            "min_len": int(stat["min_len"]),
                            "merges": int(stat["merges"]),
                            "added_tokens": int(stat["added_tokens"]),
                            "vocab_before": int(stat["vocab_before"]),
                            "vocab_after": int(stat["vocab_after"]),
                        }
                    )
                job.tokenization["current_stage"] = None
                job.tokenization["vocab_size"] = tokenizer.vocab_size
                job.tokenization["merges"] = len(tokenizer.merges)

            ids = tokenizer.encode(text)
            if tokenizer.decode(ids) != text:
                raise RuntimeError("BPE round-trip failed: decode(encode(text)) != text")
            with job.lock:
                job.tokenization["tokens"] = len(ids)
                job.tokenization["chars_per_token"] = len(text) / max(1, len(ids))
                job.tokenization["preview_tokens"] = [tokenizer.vocab[i] for i in ids[:48]]
            job.log(
                "ok",
                f"BPE готов: vocabulary={tokenizer.vocab_size}, merges={len(tokenizer.merges)}, "
                f"токенов={len(ids):,}, сжатие={len(text) / max(1, len(ids)):.2f} симв./токен".replace(
                    ",", " "
                ),
            )

            tokenizer_path = job.artifacts_dir / f"{job.id}-tokenizer.json"
            ids_path = job.artifacts_dir / f"{job.id}-tokenized_ids.json"
            tokenizer_path.write_text(
                json.dumps(tokenizer.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            ids_path.write_text(json.dumps(ids, separators=(",", ":")), encoding="utf-8")
            job.add_file("tokenizer.json", tokenizer_path)
            job.add_file("tokenized_ids.json", ids_path)
            if job.cancel_event.is_set():
                raise JobCancelled()

            train_ids, val_ids, test_ids = split_contiguous(ids, (0.8, 0.1, 0.1))
            with job.lock:
                job.tokenization["splits"] = {
                    "train": {"tokens": len(train_ids), "windows": 0},
                    "val": {"tokens": len(val_ids), "windows": 0},
                    "test": {"tokens": len(test_ids), "windows": 0},
                }

            requested_seq_len = cfg["seq_len"]
            if str(requested_seq_len).strip().lower() == "auto":
                seq_len = choose_auto_seq_len(len(train_ids), len(val_ids), len(test_ids))
                with job.lock:
                    job.config["seq_len_requested"] = "auto"
                    job.config["seq_len"] = seq_len
                job.log("info", f"seq_len=auto → выбрано окно {seq_len} токенов")
            else:
                seq_len = int(requested_seq_len)

            train_windows = make_windows(train_ids, seq_len)
            val_windows = make_windows(val_ids, seq_len)
            test_windows = make_windows(test_ids, seq_len)
            if not train_windows:
                raise ValueError(
                    f"В train {len(train_ids)} BPE-токенов — недостаточно для окна seq_len={seq_len}. "
                    "Уменьшите seq_len или загрузите текст побольше."
                )
            if not val_windows:
                raise ValueError(
                    f"В validation {len(val_ids)} BPE-токенов — недостаточно для окна seq_len={seq_len}. "
                    "Уменьшите seq_len или загрузите текст побольше."
                )
            with job.lock:
                job.tokenization["splits"] = {
                    "train": {"tokens": len(train_ids), "windows": len(train_windows)},
                    "val": {"tokens": len(val_ids), "windows": len(val_windows)},
                    "test": {"tokens": len(test_ids), "windows": len(test_windows)},
                }
            job.log(
                "info",
                f"split 80/10/10 по BPE-токенам: train={len(train_ids)}, val={len(val_ids)}, "
                f"test={len(test_ids)}; окон: {len(train_windows)}/{len(val_windows)}/"
                f"{len(test_windows)} при seq_len={seq_len}",
            )

            model_config = ECRAConfig(
                vocab_size=tokenizer.vocab_size,
                d=int(cfg["d"]),
                n_layers=int(cfg["layers"]),
                dropout=float(cfg["dropout"]),
                seq_len=seq_len,
                kernel_sizes=(3, 5, 9),
                dilations=(1, 2, 4),
                pw_hidden_mult=2,
            )
            if cfg["seed"] is not None:
                torch.manual_seed(int(cfg["seed"]))
            model = ECRA(**asdict(model_config))
            if model.num_parameters() != expected_parameter_count(model.config):
                raise RuntimeError("internal parameter-count mismatch")
            train_config = TrainConfig(
                epochs=int(cfg["epochs"]),
                batch_size=int(cfg["batch_size"]),
                lr=float(cfg["lr"]),
                weight_decay=0.01,
                grad_clip=1.0,
                warmup_steps=int(cfg["warmup_steps"]),
                min_lr_ratio=0.05,
                label_smoothing=0.0,
                eval_every=None if int(cfg["eval_every"]) == 0 else int(cfg["eval_every"]),
                patience=int(cfg["patience"]),
                min_delta=1e-4,
                seed=cfg["seed"],
            )
            steps_per_epoch = math.ceil(len(train_windows) / int(cfg["batch_size"]))
            total_steps = int(cfg["epochs"]) * steps_per_epoch
            checkpoint_path = job.artifacts_dir / f"{job.id}-best.pt"
            with job.lock:
                job.model = model
                job.training.update(
                    {
                        "epochs": int(cfg["epochs"]),
                        "total_steps": total_steps,
                        "parameters": model.num_parameters(),
                        "device": job.device,
                    }
                )
                job.training_started_at = time.time()
                job.status = "training"
                job.phase = "training"
            job.log(
                "info",
                f"ECRA: {model.num_parameters():,} параметров, d={cfg['d']}, "
                f"layers={cfg['layers']}, устройство={job.device}; обучение: "
                f"{cfg['epochs']} эпох × {steps_per_epoch} шагов = {total_steps} шагов".replace(",", " "),
            )

            def on_step(record: dict[str, Any]) -> None:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                job.on_step(record)

            def on_eval(record: dict[str, Any]) -> None:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                job.on_eval(record)

            history = train_ecra(
                model,
                train_windows,
                val_windows,
                train_config,
                checkpoint_path=checkpoint_path,
                checkpoint_extra={
                    "tokenizer": tokenizer.to_dict(),
                    "train_config": asdict(train_config),
                },
                on_eval=on_eval,
                on_step=on_step,
                device=job.device,
            )
            job.add_file("best.pt", checkpoint_path)

            test_metrics: dict[str, Any] = {}
            if test_windows:
                job.log("info", f"Оценка на test: {len(test_windows)} окон…")
                metrics = evaluate(
                    model,
                    test_windows,
                    batch_size=int(cfg["batch_size"]),
                    device=job.device,
                )
                test_metrics = metrics.to_dict()
            with job.lock:
                job.training.update(
                    {
                        "history": history.history,
                        "best_val_loss": history.best_val_loss,
                        "best_step": history.best_step,
                        "steps": history.steps,
                        "epochs_run": history.epochs_run,
                        "stopped_early": history.stopped_early,
                        "test": test_metrics or None,
                        "elapsed_seconds": time.time() - (job.training_started_at or time.time()),
                    }
                )
            summary = {
                "filename": job.filename,
                "job_id": job.id,
                "parameters": model.num_parameters(),
                "tokenization": {
                    "characters": len(text),
                    "char_alphabet": tokenizer.initial_vocab_size,
                    "tokens": len(ids),
                    "vocab_size": tokenizer.vocab_size,
                    "merges": len(tokenizer.merges),
                    "chars_per_token": len(text) / max(1, len(ids)),
                    "stages": [
                        {"min_freq": s.min_freq, "min_len": s.min_len} for s in tokenizer.stages
                    ],
                    "stage_stats": tokenizer.stage_stats,
                },
                "model_config": asdict(model.config),
                "train_config": asdict(train_config),
                "windows": {
                    "train": len(train_windows),
                    "val": len(val_windows),
                    "test": len(test_windows),
                },
                "split_tokens": {
                    "train": len(train_ids),
                    "val": len(val_ids),
                    "test": len(test_ids),
                },
                "best_val_loss": history.best_val_loss,
                "best_step": history.best_step,
                "steps": history.steps,
                "epochs_run": history.epochs_run,
                "stopped_early": history.stopped_early,
                "test": test_metrics,
                "history": history.history,
            }
            metrics_path = job.artifacts_dir / f"{job.id}-metrics.json"
            metrics_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            job.add_file("metrics.json", metrics_path)
            with job.lock:
                job.status = "done"
                job.phase = "done"
                job.finished_at = time.time()
            if test_metrics:
                job.log(
                    "ok",
                    f"ECRA обучена: best val loss={history.best_val_loss:.4f}, "
                    f"test loss={test_metrics['loss']:.4f}, "
                    f"bits/token={test_metrics['bits_per_token']:.4f}",
                )
            else:
                job.log("ok", f"ECRA обучена: best val loss={history.best_val_loss:.4f}")
            job.log("ok", "Готово. Модель можно проверить генерацией ниже.")
            self._persist_snapshot(job)
        except JobCancelled:
            with job.lock:
                job.status = "cancelled"
                job.phase = "cancelled"
                job.finished_at = time.time()
            job.log("warn", "Задача остановлена пользователем")
            self._persist_snapshot(job)
        except Exception as exc:  # noqa: BLE001 - report all job failures to the UI
            with job.lock:
                job.status = "error"
                job.phase = "error"
                job.error = str(exc)
                job.finished_at = time.time()
            job.log("error", f"Ошибка: {exc}")
            traceback.print_exc()
            self._persist_snapshot(job)

    def _run_continuation(self, job: Job, source_id: str, force: bool) -> None:
        """Resume a finished/cancelled job from its best checkpoint."""

        try:
            source = self.get_job(source_id)
            with source.lock:
                checkpoint_path_source = source.files.get("best.pt")
                if checkpoint_path_source is None or not Path(checkpoint_path_source).is_file():
                    raise FileNotFoundError(f"У задачи {source_id} нет best.pt")
                source_best = source.training.get("best_val_loss")
                source_best_step = source.training.get("best_step")
                source_filename = source.filename

            tokenizer_data = json.loads(
                job.files["tokenizer.json"].read_text(encoding="utf-8")
            )
            tokenizer = BPETokenizer.from_dict(tokenizer_data)
            ids = json.loads(job.files["tokenized_ids.json"].read_text(encoding="utf-8"))
            model, _ = load_model_from_checkpoint(checkpoint_path_source, map_location="cpu")
            model.to(job.device)
            seq_len = int(model.config.seq_len)
            train_ids, val_ids, test_ids = split_contiguous(ids, (0.8, 0.1, 0.1))
            train_windows = make_windows(train_ids, seq_len)
            val_windows = make_windows(val_ids, seq_len)
            test_windows = make_windows(test_ids, seq_len)
            if not train_windows or not val_windows:
                raise ValueError("Недостаточно токенов для продолжения обучения")

            cfg = job.config
            batch_size = int(cfg["batch_size"])
            epochs = int(cfg["epochs"])
            lr = float(cfg["lr"])
            steps_per_epoch = math.ceil(len(train_windows) / batch_size)
            total_steps = epochs * steps_per_epoch
            with job.lock:
                job.tokenizer = tokenizer
                job.model = model
                job.training_started_at = time.time()
                job.training.update(
                    {
                        "epochs": epochs,
                        "total_steps": total_steps,
                        "parameters": model.num_parameters(),
                        "device": job.device,
                        "best_val_loss": None,
                        "best_step": None,
                    }
                )
            job.log(
                "info",
                f"Продолжение задачи {source_id} из best.pt: "
                f"исходный best val={source_best:.4f} (шаг {source_best_step})"
                if isinstance(source_best, (int, float))
                else f"Продолжение задачи {source_id} из best.pt",
            )
            job.log(
                "info",
                f"Новый cosine-цикл из best.pt: эпох={epochs}, шагов={total_steps}, "
                f"lr={lr:g}, warmup=0, batch={batch_size}; "
                f"early stopping {'отключён (forced)' if force else 'по patience=' + str(cfg['patience'])}.",
            )

            train_config = TrainConfig(
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=0.01,
                grad_clip=1.0,
                warmup_steps=0,
                min_lr_ratio=0.05,
                label_smoothing=0.0,
                eval_every=None if int(cfg["eval_every"]) == 0 else int(cfg["eval_every"]),
                patience=int(cfg["patience"]),
                min_delta=1e-4,
                seed=cfg["seed"],
            )
            checkpoint_path = job.artifacts_dir / f"{job.id}-best.pt"

            def on_step(record: dict[str, Any]) -> None:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                job.on_step(record)

            def on_eval(record: dict[str, Any]) -> None:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                job.on_eval(record)

            history = train_ecra(
                model,
                train_windows,
                val_windows,
                train_config,
                checkpoint_path=checkpoint_path,
                checkpoint_extra={
                    "tokenizer": tokenizer.to_dict(),
                    "train_config": asdict(train_config),
                },
                on_eval=on_eval,
                on_step=on_step,
                device=job.device,
            )
            job.add_file("best.pt", checkpoint_path)

            test_metrics: dict[str, Any] = {}
            if test_windows:
                job.log("info", f"Оценка на test: {len(test_windows)} окон…")
                test_metrics = evaluate(
                    model,
                    test_windows,
                    batch_size=batch_size,
                    device=job.device,
                ).to_dict()
            improved_source = (
                isinstance(source_best, (int, float))
                and history.best_val_loss < float(source_best) - 1e-9
            )
            continuation = copy.deepcopy(job.training.get("continuation") or {})
            continuation.update(
                {
                    "source_best_val_loss": source_best,
                    "source_best_step": source_best_step,
                    "improved_source_best": bool(improved_source),
                }
            )
            with job.lock:
                job.training.update(
                    {
                        "history": history.history,
                        "best_val_loss": history.best_val_loss,
                        "best_step": history.best_step,
                        "steps": history.steps,
                        "epochs_run": history.epochs_run,
                        "stopped_early": history.stopped_early,
                        "test": test_metrics or None,
                        "elapsed_seconds": time.time()
                        - (job.training_started_at or time.time()),
                        "continuation": continuation,
                    }
                )
                job.status = "done"
                job.phase = "done"
                job.finished_at = time.time()

            tokenization_values = job.tokenization
            summary = {
                "filename": source_filename,
                "job_id": job.id,
                "parent_job_id": source_id,
                "continuation": continuation,
                "parameters": model.num_parameters(),
                "tokenization": {
                    "characters": tokenization_values.get("characters", 0),
                    "char_alphabet": tokenization_values.get("char_alphabet", 0),
                    "tokens": tokenization_values.get("tokens", 0),
                    "vocab_size": tokenizer.vocab_size,
                    "merges": len(tokenizer.merges),
                    "chars_per_token": tokenization_values.get("chars_per_token", 0.0),
                    "stage_stats": tokenizer.stage_stats,
                },
                "model_config": asdict(model.config),
                "train_config": asdict(train_config),
                "windows": {
                    "train": len(train_windows),
                    "val": len(val_windows),
                    "test": len(test_windows),
                },
                "split_tokens": {
                    "train": len(train_ids),
                    "val": len(val_ids),
                    "test": len(test_ids),
                },
                "best_val_loss": history.best_val_loss,
                "best_step": history.best_step,
                "steps": history.steps,
                "epochs_run": history.epochs_run,
                "stopped_early": history.stopped_early,
                "test": test_metrics,
                "history": history.history,
                "forced": force,
            }
            metrics_path = job.artifacts_dir / f"{job.id}-metrics.json"
            metrics_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            job.add_file("metrics.json", metrics_path)
            if test_metrics:
                job.log(
                    "ok",
                    f"Продолжение завершено: best val loss={history.best_val_loss:.4f}, "
                    f"test loss={test_metrics['loss']:.4f}; "
                    f"{'улучшен исходный best' if improved_source else 'исходный best не улучшен'}.",
                )
            else:
                job.log("ok", f"Продолжение завершено: best val loss={history.best_val_loss:.4f}")
            self._persist_snapshot(job)
        except JobCancelled:
            with job.lock:
                job.status = "cancelled"
                job.phase = "cancelled"
                job.finished_at = time.time()
            job.log("warn", "Продолжение остановлено пользователем")
            self._persist_snapshot(job)
        except Exception as exc:  # noqa: BLE001
            with job.lock:
                job.status = "error"
                job.phase = "error"
                job.error = str(exc)
                job.finished_at = time.time()
            job.log("error", f"Ошибка продолжения: {exc}")
            traceback.print_exc()
            self._persist_snapshot(job)

    # -------------------------------------------------------------- generation
    def generate_text(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        job = self.get_job(job_id)
        with job.lock:
            if job.status != "done" or job.model is None or job.tokenizer is None:
                raise JobNotReady("Генерация доступна только после успешного завершения обучения")
            model = job.model
            tokenizer = job.tokenizer
            device = job.device
        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("Введите промпт")
        try:
            prompt_ids = tokenizer.encode(prompt)
        except ValueError as exc:
            raise ValueError(f"Промпт не удалось закодировать: {exc}") from None
        if not prompt_ids:
            raise ValueError("Промпт не содержит токенов")

        def as_int(name: str, default: int, low: int, high: int) -> int:
            try:
                value = int(payload.get(name, default))
            except (TypeError, ValueError):
                raise ValueError(f"Параметр {name} должен быть целым числом") from None
            if not low <= value <= high:
                raise ValueError(f"Параметр {name} должен быть в диапазоне {low}..{high}")
            return value

        def as_float(name: str, default: float) -> float:
            try:
                value = float(payload.get(name, default))
            except (TypeError, ValueError):
                raise ValueError(f"Параметр {name} должен быть числом") from None
            if not math.isfinite(value):
                raise ValueError(f"Параметр {name} должен быть конечным числом")
            return value

        max_new_tokens = as_int("max_new_tokens", 64, 1, 1024)
        temperature = as_float("temperature", 0.9)
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature должна быть в диапазоне 0..2")
        top_k_raw = payload.get("top_k", 40)
        if top_k_raw in (None, "", 0, "0"):
            top_k: Optional[int] = None
        else:
            top_k = as_int("top_k", 40, 1, 100_000)
        top_p = as_float("top_p", 0.95)
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p должен быть в диапазоне (0, 1]")
        repetition_penalty = as_float("repetition_penalty", 1.0)
        if not 1.0 <= repetition_penalty <= 10.0:
            raise ValueError("repetition_penalty должен быть в диапазоне 1..10")
        seed = payload.get("seed", 42)
        if seed not in (None, ""):
            seed = as_int("seed", 42, 0, 2**32 - 1)
            torch.manual_seed(seed)

        with job.gen_lock:
            new_ids = generate(
                prompt_ids,
                model,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seq_len=model.config.seq_len,
                repetition_penalty=repetition_penalty,
                device=device,
            )
        assert isinstance(new_ids, list)
        full_ids = list(prompt_ids) + list(new_ids)
        return {
            "text": tokenizer.decode(full_ids),
            "new_text": tokenizer.decode(new_ids),
            "prompt_tokens": len(prompt_ids),
            "new_tokens": len(new_ids),
            "full_tokens": len(full_ids),
        }


# --------------------------------------------------------------------------- HTTP


class StudioHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        manager: StudioManager,
        html_path: Path,
        max_upload_bytes: int,
    ) -> None:
        self.manager = manager
        self.html_path = Path(html_path)
        self.max_upload_bytes = int(max_upload_bytes)
        super().__init__(server_address, handler_class)


class StudioHandler(BaseHTTPRequestHandler):
    server: StudioHTTPServer

    # Keep the console clean; the UI gets progress through the API.
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    # ----------------------------------------------------------------- helpers
    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_body(self) -> bytes:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            raise ValueError("Некорректный Content-Length") from None
        if length < 0:
            raise ValueError("Некорректный Content-Length")
        if length > self.server.max_upload_bytes:
            raise ValueError(
                f"Файл слишком большой: лимит {self.server.max_upload_bytes // (1024 * 1024)} МБ"
            )
        body = self.rfile.read(length) if length else b""
        if len(body) != length:
            raise ValueError("Соединение закрыто до передачи файла целиком")
        return body

    def _read_json_body(self, max_bytes: int = 256 * 1024) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            raise ValueError("Некорректный Content-Length") from None
        if length < 0 or length > max_bytes:
            raise ValueError("Слишком большое тело запроса")
        body = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("Ожидался JSON") from None
        if not isinstance(payload, dict):
            raise ValueError("JSON должен быть объектом")
        return payload

    # --------------------------------------------------------------------- GET
    def do_GET(self) -> None:  # noqa: N802
        try:
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except KeyError:
            self._send_json(404, {"error": "Задача не найдена"})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send_json(500, {"error": f"Внутренняя ошибка сервера: {exc}"})

    def _handle_get(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        manager = self.server.manager

        if path in ("/", "/index.html", "/studio.html"):
            try:
                html = self.server.html_path.read_bytes()
            except OSError:
                self._send_json(500, {"error": "studio.html не найден"})
                return
            self._send_bytes(200, html, "text/html; charset=utf-8")
            return

        if path == "/favicon.ico":
            self._send_bytes(204, b"", "image/x-icon")
            return

        if path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "torch": torch.__version__,
                    "device": manager.device,
                    "cuda": torch.cuda.is_available(),
                    "max_upload_bytes": manager.max_upload_bytes,
                    "max_upload_mb": round(manager.max_upload_bytes / (1024 * 1024), 1),
                },
            )
            return

        if path == "/api/jobs":
            self._send_json(200, {"jobs": manager.list_summaries()})
            return

        parts = [segment for segment in path.split("/") if segment]
        if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
            try:
                snapshot = manager.snapshot(parts[2])
            except KeyError:
                self._send_json(404, {"error": "Задача не найдена"})
                return
            self._send_json(200, snapshot)
            return

        if len(parts) == 5 and parts[:2] == ["api", "jobs"] and parts[3] == "files":
            job_id, name = parts[2], parts[4]
            try:
                job = manager.get_job(job_id)
            except KeyError:
                self._send_json(404, {"error": "Задача не найдена"})
                return
            with job.lock:
                file_path = job.files.get(name)
            if file_path is None or not Path(file_path).is_file():
                self._send_json(404, {"error": "Файл ещё не готов или не найден"})
                return
            data = Path(file_path).read_bytes()
            content_type = (
                "application/json; charset=utf-8"
                if name.endswith(".json")
                else "application/octet-stream"
            )
            download_name = f"ecra-{job_id}-{name}"
            self._send_bytes(
                200,
                data,
                content_type,
                {"Content-Disposition": f'attachment; filename="{download_name}"'},
            )
            return

        self._send_json(404, {"error": "Не найдено"})

    # ------------------------------------------------------------------ DELETE
    def do_DELETE(self) -> None:  # noqa: N802
        try:
            path = unquote(urlparse(self.path).path)
            parts = [segment for segment in path.split("/") if segment]
            if len(parts) == 3 and parts[:2] == ["api", "jobs"]:
                self.server.manager.delete_job(parts[2])
                self._send_json(200, {"ok": True, "deleted": parts[2]})
                return
            self._send_json(404, {"error": "Не найдено"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except JobBusy as exc:
            self._send_json(409, {"error": str(exc)})
        except KeyError:
            self._send_json(404, {"error": "Задача не найдена"})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send_json(500, {"error": f"Внутренняя ошибка сервера: {exc}"})

    # -------------------------------------------------------------------- POST
    def do_POST(self) -> None:  # noqa: N802
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except JobBusy as exc:
            self._send_json(409, {"error": str(exc)})
        except JobNotReady as exc:
            self._send_json(409, {"error": str(exc)})
        except KeyError:
            self._send_json(404, {"error": "Задача не найдена"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send_json(500, {"error": f"Внутренняя ошибка сервера: {exc}"})

    def _handle_post(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        params = parse_qs(parsed.query, keep_blank_values=True)
        manager = self.server.manager

        if path == "/api/jobs":
            body = self._read_body()
            if not body:
                raise ValueError("Файл пуст")
            filename = Path(str(_qget(params, "filename", "corpus.txt")).replace("\\", "/")).name
            if not filename:
                filename = "corpus.txt"
            encoding = str(_qget(params, "encoding", "utf-8"))
            try:
                codecs.lookup(encoding)
            except LookupError:
                raise ValueError(f"Неизвестная кодировка: {encoding}") from None
            try:
                text = body.decode(encoding)
            except UnicodeDecodeError as exc:
                raise ValueError(
                    f"Не удалось декодировать файл в {encoding}: {exc}. "
                    "Попробуйте другую кодировку (например, cp1251)."
                ) from None
            if not text:
                raise ValueError("Файл пуст")
            config = parse_config(params)
            job_id = manager.start_job(text, filename, config)
            self._send_json(201, {"job_id": job_id, "status": "queued"})
            return

        parts = [segment for segment in path.split("/") if segment]
        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "cancel":
            manager.cancel(parts[2])
            self._send_json(200, {"ok": True, "job_id": parts[2]})
            return

        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "continue":
            payload = self._read_json_body()
            child_id = manager.continue_job(parts[2], payload)
            self._send_json(
                201,
                {"job_id": child_id, "parent_job_id": parts[2], "status": "training"},
            )
            return

        if len(parts) == 4 and parts[:2] == ["api", "jobs"] and parts[3] == "generate":
            payload = self._read_json_body()
            result = manager.generate_text(parts[2], payload)
            self._send_json(200, result)
            return

        self._send_json(404, {"error": "Не найдено"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    html_path: str | Path,
    artifacts_dir: str | Path = "runs/web",
    max_upload_bytes: int = 25 * 1024 * 1024,
) -> StudioHTTPServer:
    manager = StudioManager(artifacts_dir, max_upload_bytes=max_upload_bytes)
    return StudioHTTPServer(
        (host, int(port)),
        StudioHandler,
        manager=manager,
        html_path=Path(html_path),
        max_upload_bytes=max_upload_bytes,
    )


def find_studio_html() -> Optional[Path]:
    candidates = [
        Path(__file__).resolve().parent.parent / "studio.html",
        Path(__file__).resolve().parent / "studio.html",
        Path.cwd() / "studio.html",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python serve_studio.py",
        description="ECRA Studio — локальный веб-интерфейс: txt → BPE → обучение ECRA.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="адрес (по умолчанию 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="порт (по умолчанию 8765)")
    parser.add_argument("--artifacts-dir", default="runs/web", help="каталог артефактов (runs/web)")
    parser.add_argument("--html", default=None, help="путь к studio.html")
    parser.add_argument(
        "--max-upload-mb", type=float, default=25.0, help="максимальный размер файла в МБ (25)"
    )
    parser.add_argument("--no-open", action="store_true", help="не открывать браузер автоматически")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    html_path = Path(args.html) if args.html else find_studio_html()
    if html_path is None or not html_path.is_file():
        print(
            "ECRA Studio: не найден studio.html; запустите из корня проекта или укажите --html",
            file=sys.stderr,
        )
        return 2
    if args.max_upload_mb <= 0:
        print("ECRA Studio: --max-upload-mb должен быть > 0", file=sys.stderr)
        return 2
    max_upload_bytes = int(args.max_upload_mb * 1024 * 1024)
    try:
        server = create_server(
            args.host,
            args.port,
            html_path=html_path,
            artifacts_dir=args.artifacts_dir,
            max_upload_bytes=max_upload_bytes,
        )
    except OSError as exc:
        print(f"ECRA Studio: не удалось запустить сервер: {exc}", file=sys.stderr)
        return 2

    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{actual_port}/"
    print(f"ECRA Studio: {url}", flush=True)
    print(f"артефакты: {Path(args.artifacts_dir).resolve()}", flush=True)
    print("Ctrl+C — остановить сервер.", flush=True)

    if not args.no_open:
        timer = threading.Timer(0.7, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nОстановка сервера…", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
