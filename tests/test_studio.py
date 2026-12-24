import json
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ecra.studio import choose_auto_seq_len, create_server, parse_config

ROOT = Path(__file__).resolve().parent.parent
ARTIFACT_ROOT = ROOT / ".test-artifacts"
ARTIFACT_ROOT.mkdir(exist_ok=True)
STUDIO_DIR = ARTIFACT_ROOT / "studio"
STUDIO_DIR.mkdir(exist_ok=True)
STUDIO_HTML = ROOT / "studio.html"


def http_raw(method: str, url: str, data: bytes | None = None, headers: dict | None = None):
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read(), dict(response.headers)
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), dict(exc.headers)


def http_json(method: str, url: str, payload: dict | None = None):
    body = None
    headers = {}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    status, raw, response_headers = http_raw(method, url, body, headers)
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        decoded = {"raw": raw}
    return status, decoded, response_headers


class StudioServerTests(unittest.TestCase):
    def setUp(self):
        self.server = create_server(
            "127.0.0.1",
            0,
            html_path=STUDIO_HTML,
            artifacts_dir=STUDIO_DIR,
            max_upload_bytes=5 * 1024 * 1024,
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        # addCleanup is LIFO: shutdown, close, join.
        self.addCleanup(self.thread.join, 3.0)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def _cleanup_job(self, job_id: str) -> None:
        for path in STUDIO_DIR.glob(f"{job_id}-*"):
            path.unlink(missing_ok=True)

    def _start_job(self, text: str, **overrides):
        params = {
            "filename": "тест-корпус.txt",
            "encoding": "utf-8",
            "seq_len": "auto",
            "d": "8",
            "layers": "1",
            "dropout": "0.0",
            "epochs": "2",
            "batch_size": "4",
            "lr": "0.001",
            "warmup_steps": "1",
            "eval_every": "1",
            "patience": "5",
            "seed": "1",
            "stage1_min_freq": "60",
            "stage1_min_len": "2",
            "stage2_min_freq": "35",
            "stage2_min_len": "3",
        }
        params.update({key: str(value) for key, value in overrides.items()})
        url = self.base + "/api/jobs?" + urllib.parse.urlencode(params)
        status, raw, _ = http_raw(
            "POST", url, text.encode("utf-8"), {"Content-Type": "application/octet-stream"}
        )
        data = json.loads(raw.decode("utf-8"))
        return status, data

    def _snapshot(self, job_id: str):
        return http_json("GET", self.base + f"/api/jobs/{job_id}")

    def _wait_terminal(self, job_id: str, timeout: float = 120.0):
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            status, data, _ = self._snapshot(job_id)
            self.assertEqual(status, 200, msg=data)
            last = data
            if data["status"] in {"done", "error", "cancelled"}:
                return data
            time.sleep(0.05)
        self.fail(f"job did not finish in {timeout}s; last status: {last}")

    def test_upload_tokenize_train_download_and_generate(self):
        status, raw, headers = http_raw("GET", self.base + "/")
        self.assertEqual(status, 200)
        html = raw.decode("utf-8")
        self.assertIn("ECRA Studio", html)
        self.assertIn('id="dropzone"', html)
        self.assertIn('id="lossChart"', html)
        self.assertIn('id="fileInput"', html)
        self.assertIn('id="fileList"', html)
        self.assertRegex(html, r'<input[^>]*id="fileInput"[^>]*multiple')
        self.assertIn("text/html", headers.get("Content-Type", ""))

        status, health, _ = http_json("GET", self.base + "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(health["ok"])
        self.assertEqual(health["max_upload_bytes"], 5 * 1024 * 1024)
        self.assertIn("torch", health)

        # The same corpus as the BPE tests: stage 1 → 'xy', 'ab'; stage 2 → 'abab'.
        text = "abab " * 45 + "xy " * 100
        status, started = self._start_job(text)
        self.assertEqual(status, 201, msg=started)
        job_id = started["job_id"]
        self.addCleanup(self._cleanup_job, job_id)

        snapshot = self._wait_terminal(job_id)
        self.assertEqual(snapshot["status"], "done", msg=json.dumps(snapshot["logs"], ensure_ascii=False))
        self.assertIsNone(snapshot["error"])
        self.assertEqual(snapshot["filename"], "тест-корпус.txt")

        tokenization = snapshot["tokenization"]
        self.assertEqual(tokenization["characters"], 525)
        self.assertEqual(tokenization["char_alphabet"], 5)
        self.assertEqual(tokenization["vocab_size"], 8)
        self.assertEqual(tokenization["merges"], 3)
        self.assertEqual(tokenization["tokens"], 290)
        self.assertEqual(len(tokenization["preview_tokens"]), 48)
        self.assertEqual(tokenization["splits"]["train"], {"tokens": 232, "windows": 9})
        self.assertEqual(tokenization["splits"]["val"], {"tokens": 29, "windows": 1})
        self.assertEqual(tokenization["splits"]["test"], {"tokens": 29, "windows": 1})
        stage1, stage2 = tokenization["stages"]
        self.assertEqual((stage1["min_freq"], stage1["min_len"]), (60, 2))
        self.assertEqual((stage2["min_freq"], stage2["min_len"]), (35, 3))
        self.assertEqual((stage1["merges"], stage1["added_tokens"]), (2, 2))
        self.assertEqual((stage1["vocab_before"], stage1["vocab_after"]), (5, 7))
        self.assertEqual((stage2["merges"], stage2["added_tokens"]), (1, 1))
        self.assertEqual((stage2["vocab_before"], stage2["vocab_after"]), (7, 8))
        self.assertEqual(stage2["last_merge"], "abab")

        training = snapshot["training"]
        self.assertEqual(training["epochs"], 2)
        self.assertEqual(training["total_steps"], 6)
        self.assertEqual(training["step"], 6)
        self.assertEqual(training["steps"], 6)
        self.assertEqual(len(training["history"]), 6)
        self.assertEqual(len(training["step_history"]), 6)
        self.assertEqual([p["step"] for p in training["step_history"]], [1, 2, 3, 4, 5, 6])
        self.assertIsNotNone(training["test"])
        self.assertGreater(training["test"]["tokens"], 0)
        self.assertGreater(training["test"]["loss"], 0)
        self.assertAlmostEqual(
            training["best_val_loss"], min(r["val_loss"] for r in training["history"]), places=6
        )
        self.assertGreaterEqual(training["step_history"][-1]["loss"], 0)
        self.assertIsNotNone(training["parameters"])
        self.assertEqual(training["device"], snapshot["device"])

        self.assertEqual(snapshot["config"]["seq_len"], 24)
        self.assertEqual(snapshot["config"]["seq_len_requested"], "auto")

        names = [a["name"] for a in snapshot["artifacts"]]
        self.assertEqual(set(names), {"tokenizer.json", "tokenized_ids.json", "best.pt", "metrics.json"})
        downloaded = {}
        for artifact in snapshot["artifacts"]:
            status, raw, headers = http_raw("GET", self.base + artifact["url"])
            self.assertEqual(status, 200, msg=artifact["name"])
            self.assertEqual(len(raw), artifact["size"])
            self.assertIn("attachment", headers.get("Content-Disposition", ""))
            downloaded[artifact["name"]] = raw
        tokenizer_json = json.loads(downloaded["tokenizer.json"].decode("utf-8"))
        self.assertEqual(tokenizer_json["type"], "bpe")
        self.assertEqual(tokenizer_json["vocab_size"] if "vocab_size" in tokenizer_json else len(tokenizer_json["vocab"]), 8)
        self.assertEqual(len(json.loads(downloaded["tokenized_ids.json"].decode("utf-8"))), 290)
        metrics_json = json.loads(downloaded["metrics.json"].decode("utf-8"))
        self.assertEqual(metrics_json["job_id"], job_id)
        self.assertEqual(metrics_json["split_tokens"]["train"], 232)
        self.assertTrue(downloaded["best.pt"].startswith(b"PK"))

        status, gen, _ = http_json(
            "POST",
            self.base + f"/api/jobs/{job_id}/generate",
            {
                "prompt": "abab xy",
                "max_new_tokens": 3,
                "temperature": 0.0,
                "top_k": 5,
                "top_p": 0.95,
                "repetition_penalty": 1.0,
                "seed": 1,
            },
        )
        self.assertEqual(status, 200, msg=gen)
        self.assertTrue(gen["text"].startswith("abab xy"))
        self.assertEqual(gen["prompt_tokens"], 3)
        self.assertEqual(gen["new_tokens"], 3)

        status, listing, _ = http_json("GET", self.base + "/api/jobs")
        self.assertEqual(status, 200)
        self.assertTrue(any(item["id"] == job_id and item["status"] == "done" for item in listing["jobs"]))

        # Unknown job and malformed upload are reported as JSON errors.
        status, error, _ = http_json("GET", self.base + "/api/jobs/does-not-exist")
        self.assertEqual(status, 404)
        self.assertIn("error", error)
        status, error = self._start_job(text, epochs=0)
        self.assertEqual(status, 400)
        self.assertIn("epochs", error["error"])
        status, error, _ = http_raw("POST", self.base + "/api/jobs?filename=empty.txt", b"")
        self.assertEqual(status, 400)

    def test_cancel_and_single_active_job(self):
        text = "abab " * 45 + "xy " * 100
        status, started = self._start_job(
            text,
            epochs="2000",
            batch_size="32",
            eval_every="0",
            patience="1000",
            lr="0.0003",
        )
        self.assertEqual(status, 201, msg=started)
        job_id = started["job_id"]
        self.addCleanup(self._cleanup_job, job_id)

        # A second training job is rejected while the first one is active.
        second_status, second = self._start_job(text)
        self.assertEqual(second_status, 409, msg=second)
        self.assertIn("error", second)

        # Generation is not available before training has finished.
        gen_status, gen_error, _ = http_json(
            "POST",
            self.base + f"/api/jobs/{job_id}/generate",
            {"prompt": "abab"},
        )
        self.assertEqual(gen_status, 409, msg=gen_error)

        cancel_status, cancelled, _ = http_json(
            "POST", self.base + f"/api/jobs/{job_id}/cancel", {}
        )
        self.assertEqual(cancel_status, 200, msg=cancelled)
        snapshot = self._wait_terminal(job_id, timeout=60)
        self.assertEqual(snapshot["status"], "cancelled")
        self.assertIsNone(snapshot["error"])
        self.assertTrue(any("остановлена" in entry["text"].lower() for entry in snapshot["logs"]))

        # After cancellation the server can start a new job again.
        status, started2 = self._start_job(text, epochs="1", eval_every="0")
        self.assertEqual(status, 201, msg=started2)
        self.addCleanup(self._cleanup_job, started2["job_id"])
        snapshot2 = self._wait_terminal(started2["job_id"], timeout=60)
        self.assertEqual(snapshot2["status"], "done", msg=json.dumps(snapshot2["logs"], ensure_ascii=False))

    def test_auto_seq_len_and_config_validation(self):
        self.assertEqual(choose_auto_seq_len(232, 29, 29), 24)
        self.assertEqual(choose_auto_seq_len(1000, 100, 100), 96)
        self.assertEqual(choose_auto_seq_len(5000, 700, 700), 128)
        with self.assertRaises(ValueError):
            choose_auto_seq_len(1, 1, 1)
        config = parse_config({"seq_len": ["auto"], "seed": ["random"]})
        self.assertEqual(config["seq_len"], "auto")
        self.assertIsNone(config["seed"])
        self.assertEqual(config["stage1_min_freq"], 60)
        self.assertEqual(config["stage2_min_len"], 3)
        with self.assertRaises(ValueError):
            parse_config({"epochs": ["0"]})
        with self.assertRaises(ValueError):
            parse_config({"seq_len": ["nonsense"]})
        with self.assertRaises(ValueError):
            parse_config({"lr": ["nan"]})

    def test_delete_finished_job_removes_history_and_artifacts(self):
        text = "abab " * 45 + "xy " * 100
        status, started = self._start_job(text, epochs="1", eval_every="0")
        self.assertEqual(status, 201, msg=started)
        job_id = started["job_id"]
        self.addCleanup(self._cleanup_job, job_id)
        snapshot = self._wait_terminal(job_id)
        self.assertEqual(snapshot["status"], "done", msg=json.dumps(snapshot["logs"], ensure_ascii=False))
        artifact_paths = [STUDIO_DIR / f"{job_id}-{a['name']}" for a in snapshot["artifacts"]]
        snapshot_path = STUDIO_DIR / f"{job_id}-snapshot.json"
        self.assertTrue(snapshot_path.exists())
        self.assertTrue(all(p.exists() for p in artifact_paths))

        status, deleted, _ = http_json("DELETE", self.base + f"/api/jobs/{job_id}")
        self.assertEqual(status, 200, msg=deleted)
        self.assertTrue(deleted["ok"])
        status, error, _ = self._snapshot(job_id)
        self.assertEqual(status, 404)
        self.assertIn("error", error)
        status, listing, _ = http_json("GET", self.base + "/api/jobs")
        self.assertFalse(any(item["id"] == job_id for item in listing["jobs"]))
        self.assertFalse(snapshot_path.exists())
        self.assertFalse(any(p.exists() for p in artifact_paths))

        # Deleting an unknown job is a 404.
        status, error, _ = http_json("DELETE", self.base + f"/api/jobs/{job_id}")
        self.assertEqual(status, 404)

    def test_finished_job_survives_manager_restart(self):
        from ecra.studio import StudioManager

        text = "abab " * 45 + "xy " * 100
        status, started = self._start_job(text, epochs="1", eval_every="0")
        self.assertEqual(status, 201, msg=started)
        job_id = started["job_id"]
        self.addCleanup(self._cleanup_job, job_id)
        snapshot = self._wait_terminal(job_id)
        self.assertEqual(snapshot["status"], "done", msg=json.dumps(snapshot["logs"], ensure_ascii=False))
        self.assertTrue((STUDIO_DIR / f"{job_id}-snapshot.json").exists())

        restored = StudioManager(STUDIO_DIR, max_upload_bytes=5 * 1024 * 1024)
        restored_snapshot = restored.snapshot(job_id)
        self.assertEqual(restored_snapshot["status"], "done")
        self.assertEqual(restored_snapshot["filename"], snapshot["filename"])
        self.assertEqual(restored_snapshot["training"]["step"], snapshot["training"]["step"])
        self.assertEqual(
            restored_snapshot["training"]["best_val_loss"],
            snapshot["training"]["best_val_loss"],
        )
        self.assertEqual(len(restored_snapshot["artifacts"]), len(snapshot["artifacts"]))
        restored_job = restored.get_job(job_id)
        self.assertIsNotNone(restored_job.model)
        self.assertIsNotNone(restored_job.tokenizer)
        result = restored.generate_text(
            job_id,
            {
                "prompt": "abab xy",
                "max_new_tokens": 2,
                "temperature": 0.0,
                "top_k": 5,
                "top_p": 0.95,
                "repetition_penalty": 1.0,
                "seed": 1,
            },
        )
        self.assertTrue(result["text"].startswith("abab xy"))
        self.assertEqual(result["new_tokens"], 2)

    def test_forced_continue_from_best_checkpoint(self):
        text = "abab " * 45 + "xy " * 100
        status, started = self._start_job(text, epochs="1", eval_every="1", patience="1")
        self.assertEqual(status, 201, msg=started)
        source_id = started["job_id"]
        self.addCleanup(self._cleanup_job, source_id)
        source = self._wait_terminal(source_id)
        self.assertEqual(source["status"], "done", msg=json.dumps(source["logs"], ensure_ascii=False))
        source_best = source["training"]["best_val_loss"]

        status, continuation, _ = http_json(
            "POST",
            self.base + f"/api/jobs/{source_id}/continue",
            {"additional_epochs": 2, "lr": 0.0005, "force": True},
        )
        self.assertEqual(status, 201, msg=continuation)
        child_id = continuation["job_id"]
        self.assertNotEqual(child_id, source_id)
        self.addCleanup(self._cleanup_job, child_id)
        child = self._wait_terminal(child_id)
        self.assertEqual(child["status"], "done", msg=json.dumps(child["logs"], ensure_ascii=False))
        self.assertEqual(child["parent_job_id"], source_id)
        self.assertEqual(child["config"]["epochs"], 2)
        self.assertEqual(child["config"]["warmup_steps"], 0)
        self.assertAlmostEqual(child["config"]["lr"], 0.0005)
        self.assertFalse(child["training"]["stopped_early"])
        self.assertEqual(child["training"]["epochs_run"], 2)
        self.assertTrue(child["training"]["continuation"]["force"])
        self.assertEqual(child["training"]["continuation"]["from_job_id"], source_id)
        self.assertEqual(child["training"]["continuation"]["source_best_val_loss"], source_best)
        self.assertIsNotNone(child["training"]["best_val_loss"])
        names = [artifact["name"] for artifact in child["artifacts"]]
        self.assertIn("best.pt", names)
        self.assertIn("metrics.json", names)
        self.assertTrue((STUDIO_DIR / f"{child_id}-snapshot.json").exists())

        # The source job remains intact and can be continued again later.
        status, source_after, _ = self._snapshot(source_id)
        self.assertEqual(status, 200)
        self.assertEqual(source_after["status"], "done")
        self.assertEqual(source_after["training"]["best_val_loss"], source_best)

        # Validation responses are meaningful errors, not 500s.
        status, error, _ = http_json(
            "POST", self.base + f"/api/jobs/{source_id}/continue", {"additional_epochs": 0}
        )
        self.assertEqual(status, 400)
        self.assertIn("error", error)


if __name__ == "__main__":
    unittest.main()
