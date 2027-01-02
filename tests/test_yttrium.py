import io
import json
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from ecra.yttrium import (
    LoadedModel,
    discover_models,
    format_model_table,
    load_model,
    main as yttrium_main,
    resolve_model,
)
from ecra.yttrium_web import create_server

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "saved_models"


def http_json(method: str, url: str, payload: dict | None = None, raw: bool = False):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = response.read()
            return response.status, (body if raw else json.loads(body.decode("utf-8"))
            )
    except urllib.error.HTTPError as exc:
        body = exc.read()
        return exc.code, json.loads(body.decode("utf-8"))


class YttriumDiscoveryTests(unittest.TestCase):
    def test_discovers_singles_and_zero_point_eight_ensemble(self):
        infos = discover_models(MODELS_DIR)
        names = {info.name for info in infos}
        self.assertTrue({"RetirBas 0.5", "RetirBas 0.6", "RetirBas 0.8", "RetirBas 0.8 A", "RetirBas 0.8 B", "RetirBas 0.8 C", "RetirBas 0.8 D"} <= names)
        ensemble = resolve_model("RetirBas 0.8", MODELS_DIR)
        self.assertEqual(ensemble.kind, "ensemble")
        self.assertEqual(ensemble.n_members, 5)
        self.assertEqual(ensemble.parameter_count, 300495)
        self.assertAlmostEqual(ensemble.val_loss, 3.0288857630589145, places=7)
        self.assertAlmostEqual(ensemble.test_loss, 2.8504656522426886, places=7)
        self.assertAlmostEqual(ensemble.test_perplexity, 17.295833809516015, places=5)

        singleton = resolve_model("RetirBas 0.6", MODELS_DIR)
        self.assertEqual(singleton.kind, "single")
        self.assertEqual(singleton.n_members, 1)
        self.assertEqual(singleton.parameter_count, 60099)
        self.assertAlmostEqual(singleton.val_loss, 3.3477957589285716, places=7)

        expected_params = {"3.0": 267078, "3.1": 267078, "3.4": 267078, "3.7": 7170444, "3.7.5": 7170444, "3.9": 8380816, "4.2": 431886}
        for version, expected_count in expected_params.items():
            qa = resolve_model(version, MODELS_DIR)
            self.assertEqual(qa.name, "RetirBas " + version)
            self.assertEqual(qa.kind, "single")
            self.assertEqual(qa.task, "qa")
            self.assertEqual(qa.parameter_count, expected_count)

        lm25 = resolve_model("2.5", MODELS_DIR)
        self.assertEqual(lm25.name, "RetirBas 2.5")
        self.assertEqual(lm25.kind, "single")
        self.assertEqual(lm25.task, "language_model")
        self.assertEqual(lm25.parameter_count, 188355)

        lm40 = resolve_model("4.0", MODELS_DIR)
        self.assertEqual(lm40.name, "RetirBas 4.0")
        self.assertEqual(lm40.kind, "single")
        self.assertEqual(lm40.task, "language_model")
        self.assertEqual(lm40.parameter_count, 7637975)

        lm41 = resolve_model("4.1", MODELS_DIR)
        self.assertEqual(lm41.name, "RetirBas 4.1")
        self.assertEqual(lm41.kind, "single")
        self.assertEqual(lm41.task, "qa")
        self.assertEqual(lm41.parameter_count, 12939696)
        self.assertEqual(resolve_model("4.1-qa", MODELS_DIR).name, "RetirBas 4.1")

        fusion = resolve_model("4.3", MODELS_DIR)
        self.assertEqual(fusion.name, "RetirBas 4.3")
        self.assertEqual(fusion.kind, "ensemble")
        self.assertEqual(fusion.task, "qa")
        self.assertEqual(fusion.n_members, 2)
        self.assertEqual(fusion.parameter_count, 21320512)
        self.assertEqual(load_model("4.3", MODELS_DIR).model_weights, [0.25, 0.75])

    def test_resolve_accepts_names_aliases_and_numbers(self):
        self.assertEqual(resolve_model("0.8", MODELS_DIR).name, "RetirBas 0.8")
        self.assertEqual(resolve_model("0.8 a", MODELS_DIR).name, "RetirBas 0.8 A")
        self.assertEqual(resolve_model("RetirBas-0.8/B", MODELS_DIR).name, "RetirBas 0.8 B")
        self.assertEqual(resolve_model("0.6", MODELS_DIR).name, "RetirBas 0.6")
        self.assertEqual(resolve_model(1, MODELS_DIR).kind, "ensemble")
        with self.assertRaises(ValueError):
            resolve_model("does-not-exist", MODELS_DIR)
        with self.assertRaises(ValueError):
            resolve_model("RetirBas", MODELS_DIR)  # ambiguous: several models match

    def test_table_and_cli_list_show_models(self):
        text = format_model_table(discover_models(MODELS_DIR))
        self.assertIn("RetirBas 0.8", text)
        self.assertIn("ensemble", text)
        self.assertIn("RetirBas 0.6", text)
        out = io.StringIO()
        with redirect_stdout(out):
            code = yttrium_main(["list"])
        self.assertEqual(code, 0)
        self.assertIn("RetirBas 0.8", out.getvalue())


class YttriumGenerationTests(unittest.TestCase):
    def test_single_model_generation(self):
        loaded = load_model("RetirBas 0.6", MODELS_DIR)
        self.assertEqual(loaded.kind, "single")
        self.assertEqual(loaded.n_members, 1)
        result = loaded.generate("Lotatuna", max_new_tokens=2, temperature=0.0, seed=42)
        self.assertEqual(result["model"], "RetirBas 0.6")
        self.assertEqual(result["kind"], "single")
        self.assertEqual(result["new_tokens"], 2)
        self.assertEqual(result["prompt_tokens"], len(loaded.tokenizer.encode("Lotatuna")))
        self.assertTrue(result["text"].startswith("Lotatuna"))
        self.assertEqual(result["full_tokens"], result["prompt_tokens"] + 2)

    def test_ensemble_generation_uses_all_members_and_is_seed_reproducible(self):
        loaded = load_model("RetirBas 0.8", MODELS_DIR)
        self.assertEqual(loaded.kind, "ensemble")
        self.assertEqual(loaded.n_members, 5)
        self.assertEqual(loaded.parameter_count, 300495)
        args = dict(max_new_tokens=2, temperature=0.9, top_k=40, top_p=0.95, seed=123)
        first = loaded.generate("Lotatuna", **args)
        second = loaded.generate("Lotatuna", **args)
        self.assertEqual(first["kind"], "ensemble")
        self.assertEqual(first["n_members"], 5)
        self.assertEqual(first["new_tokens"], 2)
        self.assertEqual(first["text"], second["text"])
        self.assertTrue(first["text"].startswith("Lotatuna"))

        greedy = loaded.generate("Lotatuna", max_new_tokens=1, temperature=0.0, seed=42)
        self.assertEqual(greedy["new_tokens"], 1)
        self.assertTrue(greedy["text"].startswith("Lotatuna"))

    def test_member_is_available_as_single_model(self):
        loaded = load_model("RetirBas 0.8 A", MODELS_DIR)
        self.assertEqual(loaded.kind, "single")
        self.assertEqual(loaded.info.seed, 43)
        self.assertEqual(loaded.n_members, 1)
        result = loaded.generate("Lotatuna", max_new_tokens=1, temperature=0.0)
        self.assertTrue(result["text"].startswith("Lotatuna"))

    def test_validation_errors(self):
        loaded = load_model("RetirBas 0.6", MODELS_DIR)
        with self.assertRaises(ValueError):
            loaded.generate("", max_new_tokens=2)
        with self.assertRaises(ValueError):
            loaded.generate("Lotatuna", max_new_tokens=-1)
        with self.assertRaises(ValueError):
            loaded.generate("Lotatuna", max_new_tokens=2, top_p=0.0)
        with self.assertRaises(ValueError):
            loaded.generate("Lotatuna", max_new_tokens=2, repetition_penalty=0.5)


class YttriumWebTests(unittest.TestCase):
    def setUp(self):
        self.server = create_server(
            "127.0.0.1", 0, models_dir=MODELS_DIR, html_path=ROOT / "yttrium.html"
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.addCleanup(self.thread.join, 3.0)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def test_index_models_and_generate(self):
        status, html = http_json("GET", self.base + "/", raw=True)
        self.assertEqual(status, 200)
        text = html.decode("utf-8")
        self.assertIn("Yttrium", text)
        self.assertIn('id="modelSelect"', text)
        self.assertIn('id="generateBtn"', text)
        self.assertIn('id="qaPanel"', text)
        self.assertIn('id="qaQuestion"', text)

        status, payload = http_json("GET", self.base + "/api/models")
        self.assertEqual(status, 200)
        names = [m["name"] for m in payload["models"]]
        self.assertIn("RetirBas 0.8", names)
        self.assertIn("RetirBas 0.6", names)
        self.assertIn("RetirBas 3.0", names)
        self.assertIn("RetirBas 3.1", names)
        self.assertIn("RetirBas 3.4", names)
        self.assertIn("RetirBas 3.7", names)
        self.assertIn("RetirBas 3.7.5", names)
        self.assertIn("RetirBas 3.9", names)
        self.assertIn("RetirBas 4.0", names)
        self.assertIn("RetirBas 4.1", names)
        self.assertIn("RetirBas 4.2", names)
        self.assertIn("RetirBas 4.3", names)
        ensemble = next(m for m in payload["models"] if m["name"] == "RetirBas 0.8")
        self.assertEqual(ensemble["kind"], "ensemble")
        self.assertEqual(ensemble["n_members"], 5)

        status, result = http_json(
            "POST",
            self.base + "/api/generate",
            {
                "model": "RetirBas 0.8",
                "prompt": "Lotatuna",
                "max_new_tokens": 1,
                "temperature": 0.0,
                "top_k": 40,
                "top_p": 0.95,
                "repetition_penalty": 1.0,
                "seed": 42,
            },
        )
        self.assertEqual(status, 200, msg=result)
        self.assertEqual(result["kind"], "ensemble")
        self.assertEqual(result["n_members"], 5)
        self.assertEqual(result["new_tokens"], 1)
        self.assertTrue(result["text"].startswith("Lotatuna"))

        status, error = http_json(
            "POST",
            self.base + "/api/generate",
            {"model": "no-such-model", "prompt": "Lotatuna", "max_new_tokens": 1},
        )
        self.assertEqual(status, 400)
        self.assertIn("error", error)
        status, error = http_json(
            "POST",
            self.base + "/api/generate",
            {"model": "RetirBas 0.6", "prompt": "", "max_new_tokens": 1},
        )
        self.assertEqual(status, 400)

    def test_qa_endpoint(self):
        status, result = http_json(
            "POST",
            self.base + "/api/qa",
            {"model": "RetirBas 3.4", "question": "Naenu - utts?"},
        )
        self.assertEqual(status, 200, msg=result)
        self.assertEqual(result["task"], "qa")
        self.assertTrue(result["answer"])
        self.assertNotIn("\n", result["answer"])
        self.assertNotIn("\n", result["answer"].strip())

        status, error = http_json(
            "POST", self.base + "/api/qa", {"model": "RetirBas 3.4", "question": ""}
        )
        self.assertEqual(status, 400)
        self.assertIn("error", error)
        status, error = http_json(
            "POST", self.base + "/api/qa", {"model": "RetirBas 0.6", "question": "Naenu - utts?"}
        )
        self.assertEqual(status, 400)
        self.assertIn("QA", error["error"])


if __name__ == "__main__":
    unittest.main()
