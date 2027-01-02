"""Yttrium — inference engine for saved ECRA models.

Yttrium is deliberately separate from Studio's training loop. It discovers
single models and seed ensembles in ``saved_models/`` and can generate text
from the chosen one.  For an ensemble, per-model softmax probabilities are
averaged before top-k/top-p sampling.

CLI examples (from the project root)::

    python yttrium.py list
    python yttrium.py generate --model "RetirBas 0.8" --prompt "Lotatuna"
    python yttrium.py generate -m "RetirBas 0.6" -p "Lotatuna" --max-new-tokens 32
    python yttrium.py generate                 # interactive model/prompt selection
    python yttrium.py serve --port 8767       # small local web UI
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from .generate import generate as generate_single
from .generate import sample
from .model import ECRA
from .tokenizers import tokenizer_from_dict
from .training import load_model_from_checkpoint

DEFAULT_WEB_PORT = 8767
MODELS_DIR_ENV = "ECRA_MODELS_DIR"


def default_models_dir() -> Path:
    override = os.environ.get(MODELS_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return (Path(__file__).resolve().parent.parent / "saved_models").resolve()


@dataclass(frozen=True)
class ModelInfo:
    """Small JSON-friendly description of one selectable model."""

    id: str
    name: str
    kind: str  # "single" or "ensemble"
    path: str
    n_members: int
    parameter_count: Optional[int]
    val_loss: Optional[float]
    test_loss: Optional[float]
    test_perplexity: Optional[float]
    seed: Optional[int] = None
    description: str = ""
    member_names: tuple[str, ...] = ()
    task: str = "language_model"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["member_names"] = list(self.member_names)
        return data


def _float_or_none(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def discover_models(models_dir: str | Path | None = None) -> list[ModelInfo]:
    """Find all single checkpoints and ensembles under ``models_dir``."""

    root = Path(models_dir or default_models_dir()).expanduser().resolve()
    if not root.is_dir():
        return []

    found: dict[str, ModelInfo] = {}

    # Single models are directories that contain version.json + best.pt.
    for version_path in sorted(root.rglob("version.json")):
        model_dir = version_path.parent
        if not (model_dir / "best.pt").is_file():
            continue
        try:
            data = json.loads(version_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rel = model_dir.relative_to(root).as_posix()
        training = data.get("training") or {}
        test = training.get("test") or {}
        # A member's version.json has top-level seed; old single versions have not.
        seed = data.get("seed")
        if seed is None:
            for key in ("seed",):
                if isinstance(data.get("training"), dict):
                    seed = data["training"].get(key)
        found[rel] = ModelInfo(
            id=rel,
            name=str(data.get("name") or model_dir.name),
            kind="single",
            path=rel,
            n_members=1,
            parameter_count=data.get("parameter_count"),
            val_loss=_float_or_none(training.get("best_val_loss")),
            test_loss=_float_or_none(test.get("loss")),
            test_perplexity=_float_or_none(test.get("perplexity")),
            seed=int(seed) if isinstance(seed, (int, float)) else None,
            description=str(data.get("description") or "одна ECRA-модель"),
            task=str(data.get("task") or "language_model"),
        )

    # Ensembles have ensemble.json at their root.
    for ensemble_path in sorted(root.rglob("ensemble.json")):
        ensemble_dir = ensemble_path.parent
        try:
            data = json.loads(ensemble_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        rel = ensemble_dir.relative_to(root).as_posix()
        metrics = data.get("ensemble_metrics") or {}
        member_names = tuple(
            str(item.get("name") or item.get("letter") or "") for item in data.get("members", [])
        )
        baseline = data.get("baseline_plus_one") or {}
        parts = []
        if baseline.get("name"):
            parts.append(str(baseline["name"]))
        parts.extend(name for name in member_names if name)
        found[rel] = ModelInfo(
            id=rel,
            name=str(data.get("name") or ensemble_dir.name),
            kind="ensemble",
            path=rel,
            n_members=int(data.get("n_models") or (len(member_names) + (1 if baseline else 0)) or 1),
            parameter_count=data.get("parameter_count_total"),
            val_loss=_float_or_none(metrics.get("val_loss")),
            test_loss=_float_or_none(metrics.get("test_loss")),
            test_perplexity=_float_or_none(metrics.get("test_perplexity")),
            seed=None,
            description=" + ".join(parts),
            member_names=member_names,
            task=str(data.get("task") or "language_model"),
        )

    return sorted(found.values(), key=lambda info: (info.kind == "single", info.id.lower()))


def _normalise_ref(value: str) -> str:
    return " ".join(value.strip().lower().replace("-", " ").replace("_", " ").replace("/", " ").split())


def resolve_model(reference: str | int, models_dir: str | Path | None = None) -> ModelInfo:
    """Resolve a model by number, id, folder name or display name (case-insensitive)."""

    infos = discover_models(models_dir)
    if not infos:
        raise ValueError(
            "Сохранённые модели не найдены. Укажите --models-dir или положите модели в saved_models/."
        )

    if isinstance(reference, int):
        if not 1 <= reference <= len(infos):
            raise ValueError(f"Номер модели должен быть от 1 до {len(infos)}")
        return infos[reference - 1]

    raw = str(reference).strip()
    if raw.isdigit():
        return resolve_model(int(raw), models_dir=models_dir)

    key = _normalise_ref(raw)
    # Explicit convenience aliases for the QA-mode name of the HighE model.
    if key == "4.1 qa":
        key = "4.1"
    aliases: list[tuple[str, ModelInfo]] = []
    for info in infos:
        aliases.extend(
            [
                (_normalise_ref(info.name), info),
                (_normalise_ref(info.id), info),
                (_normalise_ref(Path(info.id).name), info),
            ]
        )
    exact = [info for alias, info in aliases if alias == key]
    if exact:
        # Same model can match by both name and id; preserve first.
        for info in infos:
            if info in exact:
                return info

    # Short aliases: "0.8" → ensemble RetirBas 0.8; "0.8 a" → RetirBas 0.8 A.
    short = f"retirbas {key}"
    for alias, info in aliases:
        if alias == short:
            return info

    matches = [info for alias, info in aliases if key and key in alias]
    unique = list(dict.fromkeys(matches))
    if len(unique) == 1:
        return unique[0]
    names = ", ".join(f"{i + 1}) {info.name}" for i, info in enumerate(infos))
    if not unique:
        raise ValueError(f"Модель {raw!r} не найдена. Доступны: {names}")
    raise ValueError(
        f"Неоднозначный выбор {raw!r}: {', '.join(info.name for info in unique)}. "
        "Укажите полное имя или номер."
    )


class LoadedModel:
    """A loaded single model or an ensemble, ready for generation."""

    def __init__(
        self,
        info: ModelInfo,
        models: list[ECRA],
        tokenizer: Any,
        root: Path,
        weights: Optional[Sequence[float]] = None,
    ) -> None:
        if not models:
            raise ValueError("no models loaded")
        if weights is None:
            weights = [1.0] * len(models)
        if len(weights) != len(models):
            raise ValueError(f"expected {len(models)} model weights, got {len(weights)}")
        weights = [float(weight) for weight in weights]
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("ensemble weights must be non-negative and have a positive sum")
        self.info = info
        self.models = models
        self.model_weights = [weight / sum(weights) for weight in weights]
        self.tokenizer = tokenizer
        self.root = root
        for model in self.models:
            model.eval()
            model.to("cpu")
        self.seq_len = min(int(model.config.seq_len) for model in self.models)

    @property
    def kind(self) -> str:
        return self.info.kind

    @property
    def n_members(self) -> int:
        return len(self.models)

    @property
    def parameter_count(self) -> int:
        return sum(model.num_parameters() for model in self.models)

    @classmethod
    def load(cls, reference: str | int, models_dir: str | Path | None = None) -> "LoadedModel":
        root = Path(models_dir or default_models_dir()).expanduser().resolve()
        info = resolve_model(reference, models_dir=root)
        directory = root / info.path
        weights: Optional[Sequence[float]] = None
        if info.kind == "ensemble":
            manifest = json.loads((directory / "ensemble.json").read_text(encoding="utf-8"))
            baseline = manifest.get("baseline_plus_one") or {}
            baseline_checkpoint = directory / str(baseline.get("checkpoint", "../RetirBas-0.6/best.pt"))
            models: list[ECRA] = []
            tokenizer_data: Optional[dict[str, Any]] = None
            model, checkpoint = load_model_from_checkpoint(baseline_checkpoint, map_location="cpu")
            models.append(model)
            tokenizer_data = checkpoint.get("tokenizer")
            for member in manifest.get("members", []):
                member_dir = directory / str(member.get("directory") or member.get("letter"))
                member_model, _ = load_model_from_checkpoint(member_dir / "best.pt", map_location="cpu")
                models.append(member_model)
            if not isinstance(tokenizer_data, dict):
                tokenizer_data = json.loads(
                    (baseline_checkpoint.parent / "tokenizer.json").read_text(encoding="utf-8")
                )
            raw_weights = manifest.get("model_weights")
            if raw_weights is not None:
                if not isinstance(raw_weights, list):
                    raise ValueError("model_weights must be a list")
                weights = [float(weight) for weight in raw_weights]
        else:
            model, checkpoint = load_model_from_checkpoint(directory / "best.pt", map_location="cpu")
            models = [model]
            tokenizer_data = checkpoint.get("tokenizer")
            if not isinstance(tokenizer_data, dict):
                tokenizer_data = json.loads(
                    (directory / "tokenizer.json").read_text(encoding="utf-8")
                )
        tokenizer = tokenizer_from_dict(tokenizer_data)
        return cls(info, models, tokenizer, root, weights)

    # ------------------------------------------------------------- generation
    def _ensemble_generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
        repetition_penalty: float,
        generator: Optional[torch.Generator],
        seq_len: int,
    ) -> list[int]:
        x = torch.tensor([prompt_ids], dtype=torch.long)
        generated: list[int] = []
        with torch.no_grad():
            for _ in range(max_new_tokens):
                window = x[:, -seq_len:]
                average_probs: Optional[Tensor] = None
                for model, weight in zip(self.models, self.model_weights):
                    logits = model(window)[0][:, -1, :].float()
                    if repetition_penalty > 1.0:
                        logits = logits.clone()
                        seen = torch.unique(x[0])
                        selected = logits[0, seen]
                        logits[0, seen] = torch.where(
                            selected < 0,
                            selected * repetition_penalty,
                            selected / repetition_penalty,
                        )
                    probs = F.softmax(logits / temperature, dim=-1) if temperature > 0 else F.softmax(logits, dim=-1)
                    weighted = probs * weight
                    average_probs = weighted if average_probs is None else average_probs + weighted
                assert average_probs is not None
                if temperature == 0:
                    next_token = average_probs.argmax(dim=-1)
                else:
                    log_probs = torch.log(average_probs.clamp_min(1e-12))
                    next_token = sample(
                        log_probs,
                        temperature=1.0,
                        top_k=top_k,
                        top_p=top_p,
                        generator=generator,
                    )
                token_id = int(next_token.item())
                generated.append(token_id)
                x = torch.cat((x, next_token.view(1, 1).to(x.device)), dim=1)
        return generated

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.9,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.95,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = 42,
        generator: Optional[torch.Generator] = None,
        seq_len: Optional[int] = None,
    ) -> dict[str, Any]:
        """Generate a continuation with the selected single model or ensemble."""

        if not isinstance(prompt, str):
            raise TypeError("prompt must be a str")
        if not prompt:
            raise ValueError("Промпт пуст")
        if not isinstance(max_new_tokens, int) or not 0 <= max_new_tokens <= 2048:
            raise ValueError("max_new_tokens должен быть целым в диапазоне 0..2048")
        if temperature < 0:
            raise ValueError("temperature должна быть >= 0")
        if temperature == 0:
            # Existing sample() returns argmax before validating filters, so validate here.
            if top_k is not None and top_k < 1:
                raise ValueError("top_k должен быть >= 1 или None")
            if top_p is not None and not 0.0 < top_p <= 1.0:
                raise ValueError("top_p должен быть в диапазоне (0, 1]")
        else:
            if top_k is not None and top_k < 1:
                raise ValueError("top_k должен быть >= 1 или None")
            if top_p is not None and not 0.0 < top_p <= 1.0:
                raise ValueError("top_p должен быть в диапазоне (0, 1]")
        if repetition_penalty < 1.0:
            raise ValueError("repetition_penalty должен быть >= 1.0")
        if seq_len is not None and seq_len < 2:
            raise ValueError("seq_len должен быть >= 2")

        window_len = int(seq_len or self.seq_len)
        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("Промпт не содержит токенов")
        if generator is None and seed is not None:
            generator = torch.Generator().manual_seed(int(seed))

        started = time.perf_counter()
        if len(self.models) == 1:
            new_ids = generate_single(
                prompt_ids,
                self.models[0],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seq_len=window_len,
                repetition_penalty=repetition_penalty,
                generator=generator,
                device="cpu",
            )
            assert isinstance(new_ids, list)
        else:
            new_ids = self._ensemble_generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                generator=generator,
                seq_len=window_len,
            )
        elapsed = time.perf_counter() - started
        full_ids = list(prompt_ids) + list(new_ids)
        return {
            "model": self.info.name,
            "model_id": self.info.id,
            "kind": self.info.kind,
            "n_members": self.n_members,
            "parameter_count": self.parameter_count,
            "text": self.tokenizer.decode(full_ids),
            "new_text": self.tokenizer.decode(new_ids),
            "prompt_tokens": len(prompt_ids),
            "new_tokens": len(new_ids),
            "full_tokens": len(full_ids),
            "seed": seed,
            "settings": {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "seq_len": window_len,
            },
            "elapsed_seconds": round(elapsed, 4),
        }


def load_model(reference: str | int, models_dir: str | Path | None = None) -> LoadedModel:
    """Load a model or ensemble by number, id, folder or display name."""

    return LoadedModel.load(reference, models_dir=models_dir)


# --------------------------------------------------------------------------- CLI


def format_model_table(infos: Sequence[ModelInfo]) -> str:
    lines = ["  #  Модель                 Тип       Парам.    Val      Test     PPL"]
    for index, info in enumerate(infos, start=1):
        kind = "ensemble" if info.kind == "ensemble" else "single"
        params = f"{info.parameter_count:,}".replace(",", " ") if info.parameter_count else "—"
        val = f"{info.val_loss:.4f}" if info.val_loss is not None else "—"
        test = f"{info.test_loss:.4f}" if info.test_loss is not None else "—"
        ppl = f"{info.test_perplexity:.2f}" if info.test_perplexity is not None else "—"
        lines.append(
            f"{index:>3}  {info.name:<22} {kind:<9} {params:>8}  {val:>7}  {test:>7}  {ppl:>6}"
        )
    return "\n".join(lines)


def _choice_interactive(infos: Sequence[ModelInfo]) -> ModelInfo:
    print("Доступные модели:")
    print(format_model_table(infos))
    answer = input(f"Выберите модель [1-{len(infos)}] или имя: ").strip()
    if not answer:
        raise ValueError("Модель не выбрана")
    return resolve_model(answer)


def _add_generation_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-m", "--model", default=None, help="имя, id или номер модели; без него — интерактивный выбор")
    parser.add_argument("-p", "--prompt", default=None, help="текст промпта; без него — ввод с клавиатуры")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="сколько токенов сгенерировать (64)")
    parser.add_argument("--temperature", type=float, default=0.9, help="температура (0.9); 0 = greedy")
    parser.add_argument("--top-k", type=int, default=40, help="top-k (40); 0 отключает фильтр")
    parser.add_argument("--top-p", type=float, default=0.95, help="top-p (0.95)")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="штраф за повторы (1.0 — выкл.)")
    parser.add_argument("--seed", type=int, default=42, help="seed (42); -1 — без seed")
    parser.add_argument("--seq-len", type=int, default=None, help="окно генерации (по умолчанию из модели)")
    parser.add_argument("--models-dir", default=None, help="каталог с сохранёнными моделями (по умолчанию saved_models)")
    parser.add_argument("--json", action="store_true", help="вывести результат JSON (только метаданные/text)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python yttrium.py",
        description="Yttrium — движок запуска ECRA с выбором сохранённой модели (single или seed-ансамбль).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="показать доступные модели")
    p_list.add_argument("--models-dir", default=None)
    p_list.set_defaults(func=_cmd_list)

    p_gen = sub.add_parser("generate", help="сгенерировать продолжение выбранной моделью")
    _add_generation_args(p_gen)
    p_gen.set_defaults(func=_cmd_generate)

    p_serve = sub.add_parser("serve", help="запустить локальный веб-интерфейс Yttrium")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=DEFAULT_WEB_PORT)
    p_serve.add_argument("--models-dir", default=None)
    p_serve.add_argument("--no-open", action="store_true")
    p_serve.set_defaults(func=_cmd_serve)
    return parser


def _cmd_list(args: argparse.Namespace) -> int:
    infos = discover_models(args.models_dir)
    if not infos:
        print("Сохранённые модели не найдены.", file=sys.stderr)
        return 1
    print(format_model_table(infos))
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    infos = discover_models(args.models_dir)
    if not infos:
        print("Сохранённые модели не найдены.", file=sys.stderr)
        return 2
    if args.model:
        info = resolve_model(args.model, models_dir=args.models_dir)
    else:
        info = _choice_interactive(infos)
    prompt = args.prompt if args.prompt is not None else input("Промпт: ")
    loaded = load_model(info.id, models_dir=args.models_dir)
    generator: Optional[torch.Generator] = None
    seed = args.seed if args.seed is not None and args.seed >= 0 else None
    result = loaded.generate(
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=None if args.top_k == 0 else args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=seed,
        generator=generator,
        seq_len=args.seq_len,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(result["text"])
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    from .yttrium_web import serve

    return serve(
        host=args.host,
        port=args.port,
        models_dir=args.models_dir,
        open_browser=not args.no_open,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"yttrium: ошибка: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nyttrium: остановлено", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
