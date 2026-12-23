import io
import json
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch

from ecra import (
    ByteTokenizer,
    ECRA,
    TrainConfig,
    evaluate,
    load_model_from_checkpoint,
    make_windows,
    train_ecra,
)
from ecra.cli import main


# Keep test artefacts in a pre-created workspace directory.  (On some sandboxed
# Windows setups the system temp directory is not writable by Python child
# processes, so the tests do not depend on tempfile.TemporaryDirectory.)
ARTIFACT_ROOT = Path(__file__).resolve().parent.parent / ".test-artifacts"
ARTIFACT_ROOT.mkdir(exist_ok=True)
CLI_DIR = ARTIFACT_ROOT / "cli"
CLI_DIR.mkdir(exist_ok=True)


class TrainingTests(unittest.TestCase):
    def _data(self):
        ids = [(i * 7) % 13 for i in range(1800)]
        seq_len = 16
        train = make_windows(ids[:1200], seq_len)
        val = make_windows(ids[1200:1500], seq_len)
        test = make_windows(ids[1500:], seq_len)
        return train, val, test

    def test_training_reduces_validation_loss_and_saves_best_checkpoint(self) -> None:
        torch.manual_seed(0)
        train, val, _ = self._data()
        model = ECRA(vocab_size=13, d=16, n_layers=1, dropout=0.0, seq_len=16)
        initial = evaluate(model, val, batch_size=16)
        self.assertGreater(initial.loss, 1.0)

        cfg = TrainConfig(
            epochs=20,
            batch_size=16,
            lr=5e-3,
            weight_decay=0.0,
            warmup_steps=5,
            eval_every=None,
            patience=50,
            min_delta=1e-6,
            seed=7,
        )
        seen_records = []
        seen_steps = []
        checkpoint_path = ARTIFACT_ROOT / f"training-best-{uuid.uuid4().hex}.pt"
        self.addCleanup(lambda: checkpoint_path.unlink(missing_ok=True))
        history = train_ecra(
            model,
            train,
            val,
            cfg,
            checkpoint_path=checkpoint_path,
            checkpoint_extra={"tokenizer": ByteTokenizer().to_dict()},
            on_eval=seen_records.append,
            on_step=seen_steps.append,
        )

        self.assertTrue(checkpoint_path.exists())
        self.assertEqual(len(seen_records), len(history.history))
        self.assertEqual(len(seen_steps), 100)
        self.assertEqual(seen_steps[0]["step"], 1)
        self.assertEqual(seen_steps[-1]["step"], 100)
        self.assertEqual(seen_steps[0]["epoch"], 0)
        self.assertEqual(seen_steps[-1]["epoch"], 19)
        self.assertTrue(all({"epoch", "step", "loss", "lr", "grad_norm"} <= set(s) for s in seen_steps))
        self.assertEqual(history.epochs_run, 20)
        self.assertFalse(history.stopped_early)
        self.assertEqual(history.steps, 20 * 5)
        self.assertEqual(history.best_val_loss, min(r["val_loss"] for r in history.history))
        self.assertLess(history.best_val_loss, initial.loss * 0.5)
        self.assertEqual(history.history[0]["lr"], cfg.lr)
        self.assertLess(history.history[-1]["lr"], cfg.lr)
        self.assertTrue(all(r["val_tokens"] == len(val) * 15 for r in history.history))

        restored, checkpoint = load_model_from_checkpoint(checkpoint_path)
        self.assertEqual(restored.config, model.config)
        self.assertEqual(checkpoint["tokenizer"]["type"], "byte")
        self.assertAlmostEqual(checkpoint["val_loss"], history.best_val_loss, places=7)
        self.assertEqual(checkpoint["step"], history.best_step)

        # train_ecra restores the best weights into the original model too.
        final_metrics = evaluate(model, val, batch_size=16)
        restored_metrics = evaluate(restored, val, batch_size=16)
        self.assertAlmostEqual(final_metrics.loss, history.best_val_loss, places=6)
        self.assertAlmostEqual(restored_metrics.loss, history.best_val_loss, places=6)

        sample_batch = torch.tensor(val[:3])
        model.eval()
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(sample_batch)[0], restored(sample_batch)[0])

    def test_early_stopping_with_zero_lr(self) -> None:
        torch.manual_seed(0)
        train, val, _ = self._data()
        model = ECRA(vocab_size=13, d=8, n_layers=1, dropout=0.0, seq_len=16)
        cfg = TrainConfig(
            epochs=10,
            batch_size=32,
            lr=0.0,
            weight_decay=0.0,
            warmup_steps=0,
            eval_every=None,
            patience=1,
            min_delta=1e-4,
            seed=1,
        )
        checkpoint_path = ARTIFACT_ROOT / f"early-best-{uuid.uuid4().hex}.pt"
        self.addCleanup(lambda: checkpoint_path.unlink(missing_ok=True))
        history = train_ecra(
            model, train, val, cfg, checkpoint_path=checkpoint_path
        )
        self.assertTrue(history.stopped_early)
        self.assertEqual(history.epochs_run, 2)
        self.assertEqual(len(history.history), 2)
        self.assertTrue(history.history[0]["improved"])
        self.assertFalse(history.history[1]["improved"])
        self.assertEqual(history.best_step, 3)  # ceil(75 / 32) steps in epoch 1

    def test_window_longer_than_model_seq_len_is_rejected(self) -> None:
        train, val, _ = self._data()
        model = ECRA(vocab_size=13, d=8, n_layers=1, dropout=0.0, seq_len=8)
        with self.assertRaises(ValueError):
            train_ecra(model, train, val, TrainConfig(epochs=1, eval_every=None))
        with self.assertRaises(ValueError):
            evaluate(model, [])


class CliTests(unittest.TestCase):
    def test_train_then_generate_end_to_end(self) -> None:
        corpus = ("абвгд abcde\n" * 30).strip() + "\n"
        corpus_path = ARTIFACT_ROOT / f"corpus-{uuid.uuid4().hex}.txt"
        corpus_path.write_text(corpus, encoding="utf-8")
        self.addCleanup(corpus_path.unlink, missing_ok=True)
        run_dir = CLI_DIR
        checkpoint_path = run_dir / "best.pt"
        metrics_path = run_dir / "metrics.json"
        self.addCleanup(checkpoint_path.unlink, missing_ok=True)
        self.addCleanup(metrics_path.unlink, missing_ok=True)

        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = [
            "train",
            "--input",
            str(corpus_path),
            "--out",
            str(run_dir),
            "--tokenizer",
            "char",
            "--d",
            "16",
            "--layers",
            "1",
            "--dropout",
            "0.0",
            "--seq-len",
            "16",
            "--kernels",
            "3",
            "5",
            "--dilations",
            "1",
            "2",
            "--epochs",
            "2",
            "--batch-size",
            "8",
            "--warmup-steps",
            "2",
            "--eval-every",
            "0",
            "--patience",
            "5",
            "--seed",
            "1",
        ]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(argv)
        self.assertEqual(code, 0, msg=stderr.getvalue())

        self.assertTrue(checkpoint_path.exists())
        self.assertTrue(metrics_path.exists())
        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["model_config"]["vocab_size"], len(set(corpus)))
        self.assertEqual(summary["epochs_run"], 2)
        self.assertEqual(summary["history"][0]["epoch"], 0)
        self.assertIn("test", summary)
        self.assertIn("loss", summary["test"])
        self.assertIn("bits_per_token", summary["test"])
        # bits_per_byte is only reported for the byte-level tokenizer.

        restored, checkpoint = load_model_from_checkpoint(checkpoint_path)
        self.assertEqual(checkpoint["tokenizer"]["type"], "char")
        self.assertEqual(restored.vocab_size, len(set(corpus)))

        stdout2 = io.StringIO()
        stderr2 = io.StringIO()
        gen_argv = [
            "generate",
            "--checkpoint",
            str(checkpoint_path),
            "--prompt",
            "абв",
            "--max-new-tokens",
            "6",
            "--temperature",
            "0",
            "--top-k",
            "5",
            "--seed",
            "1",
        ]
        with redirect_stdout(stdout2), redirect_stderr(stderr2):
            gen_code = main(gen_argv)
        self.assertEqual(gen_code, 0, msg=stderr2.getvalue())
        generated_text = stdout2.getvalue()
        self.assertTrue(generated_text.startswith("абв"))
        self.assertGreaterEqual(len(generated_text.strip()), 4)


if __name__ == "__main__":
    unittest.main()
