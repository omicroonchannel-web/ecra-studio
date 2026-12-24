"""Small local web UI for Yttrium — choose a saved ECRA model and generate."""

from __future__ import annotations

import json
import math
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

from .yttrium import (
    DEFAULT_WEB_PORT,
    LoadedModel,
    default_models_dir,
    discover_models,
    resolve_model,
)

MAX_BODY_BYTES = 256 * 1024


class YttriumService:
    """Owns the model cache and serialises CPU generation requests."""

    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir).expanduser().resolve()
        self._cache: dict[str, LoadedModel] = {}
        self._cache_lock = threading.RLock()
        self._generate_lock = threading.Lock()

    def list_models(self) -> list[dict[str, Any]]:
        return [info.to_dict() for info in discover_models(self.models_dir)]

    def _loaded(self, reference: Any) -> LoadedModel:
        if reference is None:
            raise ValueError("Не выбрана модель")
        info = resolve_model(reference, self.models_dir)
        with self._cache_lock:
            loaded = self._cache.get(info.id)
            if loaded is None:
                loaded = LoadedModel.load(info.id, self.models_dir)
                self._cache[info.id] = loaded
            return loaded

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        model_ref = payload.get("model")
        prompt = payload.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("prompt должен быть строкой")

        def as_int(name: str, default: int, low: int, high: int) -> int:
            raw = payload.get(name, default)
            if isinstance(raw, bool):
                raise ValueError(f"{name} должен быть целым числом")
            try:
                value = int(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{name} должен быть целым числом") from None
            if not low <= value <= high:
                raise ValueError(f"{name} должен быть в диапазоне {low}..{high}")
            return value

        max_new_tokens = as_int("max_new_tokens", 64, 0, 2048)
        try:
            temperature = float(payload.get("temperature", 0.9))
        except (TypeError, ValueError):
            raise ValueError("temperature должен быть числом") from None
        if not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature должна быть в диапазоне 0..2")

        top_k_raw = payload.get("top_k", 40)
        if top_k_raw in (None, "", 0, "0"):
            top_k: Optional[int] = None
        else:
            top_k = as_int("top_k", 40, 1, 100_000)

        try:
            top_p = float(payload.get("top_p", 0.95))
        except (TypeError, ValueError):
            raise ValueError("top_p должен быть числом") from None
        if not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
            raise ValueError("top_p должен быть в диапазоне (0, 1]")

        try:
            repetition_penalty = float(payload.get("repetition_penalty", 1.0))
        except (TypeError, ValueError):
            raise ValueError("repetition_penalty должен быть числом") from None
        if not math.isfinite(repetition_penalty) or not 1.0 <= repetition_penalty <= 10.0:
            raise ValueError("repetition_penalty должен быть в диапазоне 1..10")

        seed_raw = payload.get("seed", 42)
        if seed_raw in (None, ""):
            seed: Optional[int] = None
        else:
            seed = as_int("seed", 42, 0, 2**32 - 1)

        seq_len_raw = payload.get("seq_len")
        seq_len: Optional[int] = None
        if seq_len_raw not in (None, ""):
            seq_len = as_int("seq_len", 128, 2, 4096)

        loaded = self._loaded(model_ref)
        with self._generate_lock:
            return loaded.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
                seq_len=seq_len,
            )

    def answer(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Answer a question with a saved QA checkpoint."""
        info = resolve_model(payload.get("model"), self.models_dir)
        if info.task != "qa":
            raise ValueError("Выбранная модель не является QA-моделью")
        question = payload.get("question", "")
        context = payload.get("context", "") or ""
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Введите вопрос.")
        if not isinstance(context, str):
            raise ValueError("context должен быть строкой")
        prompt = (f"K: {context.strip()}\n" if context.strip() else "") + f"Q: {question.strip()}\nA: "
        result = self.generate(
            {
                "model": info.id,
                "prompt": prompt,
                "max_new_tokens": payload.get("max_new_tokens", 24),
                "temperature": 0.0,
                "top_k": 0,
                "top_p": 1.0,
                "repetition_penalty": 1.0,
                "seed": payload.get("seed", 42),
            }
        )
        result["task"] = "qa"
        result["question"] = question.strip()
        result["context"] = context.strip()
        result["answer"] = str(result.get("new_text", "")).split("\n", 1)[0].strip()
        return result


class YttriumHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, *, service: YttriumService, html_path: Path):
        self.service = service
        self.html_path = Path(html_path)
        super().__init__(address, handler)


class YttriumHandler(BaseHTTPRequestHandler):
    server: YttriumHTTPServer

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: Any) -> None:
        self._send(
            status,
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def do_GET(self) -> None:  # noqa: N802
        try:
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html", "/yttrium.html"):
                try:
                    data = self.server.html_path.read_bytes()
                except OSError:
                    self._json(500, {"error": "yttrium.html не найден"})
                    return
                self._send(200, data, "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
                return
            if path == "/api/health":
                self._json(
                    200,
                    {
                        "ok": True,
                        "engine": "Yttrium",
                        "model_count": len(self.server.service.list_models()),
                        "models_dir": str(self.server.service.models_dir),
                    },
                )
                return
            if path == "/api/models":
                self._json(200, {"models": self.server.service.list_models()})
                return
            self._json(404, {"error": "Не найдено"})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._json(500, {"error": f"Внутренняя ошибка сервера: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            path = unquote(urlparse(self.path).path)
            if path not in ("/api/generate", "/api/qa"):
                self._json(404, {"error": "Не найдено"})
                return
            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError:
                raise ValueError("Некорректный Content-Length") from None
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("Слишком большое тело запроса")
            body = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError("Ожидался JSON") from None
            if not isinstance(payload, dict):
                raise ValueError("JSON должен быть объектом")
            result = self.server.service.generate(payload) if path == "/api/generate" else self.server.service.answer(payload)
            self._json(200, result)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._json(500, {"error": f"Файлы модели не найдены: {exc}"})
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._json(500, {"error": f"Внутренняя ошибка сервера: {exc}"})


def find_yttrium_html() -> Optional[Path]:
    candidates = [
        Path(__file__).resolve().parent.parent / "yttrium.html",
        Path.cwd() / "yttrium.html",
        Path(__file__).resolve().parent / "yttrium.html",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def create_server(
    host: str = "127.0.0.1",
    port: int = DEFAULT_WEB_PORT,
    *,
    models_dir: str | Path | None = None,
    html_path: str | Path | None = None,
) -> YttriumHTTPServer:
    service = YttriumService(models_dir or default_models_dir())
    resolved_html = Path(html_path) if html_path else find_yttrium_html()
    if resolved_html is None:
        raise FileNotFoundError("yttrium.html не найден; положите его рядом с проектом")
    return YttriumHTTPServer((host, int(port)), YttriumHandler, service=service, html_path=resolved_html)


def serve(
    host: str = "127.0.0.1",
    port: int = DEFAULT_WEB_PORT,
    models_dir: str | Path | None = None,
    open_browser: bool = True,
) -> int:
    try:
        server = create_server(host, port, models_dir=models_dir)
    except OSError as exc:
        print(f"Yttrium: не удалось запустить сервер: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"Yttrium: {exc}", file=sys.stderr)
        return 2

    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{display_host}:{actual_port}/"
    infos = discover_models(server.service.models_dir)
    print(f"Yttrium inference engine: {url}", flush=True)
    print(f"модели ({len(infos)}): " + ", ".join(info.name for info in infos), flush=True)
    print("Ctrl+C — остановить Yttrium.", flush=True)

    if open_browser:
        timer = threading.Timer(0.7, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nОстановка Yttrium…", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(serve())
