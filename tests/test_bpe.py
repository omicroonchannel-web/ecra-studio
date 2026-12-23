import io
import json
import unittest
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ecra import (
    DEFAULT_BPE_STAGES,
    BPEStage,
    BPETokenizer,
    load_model_from_checkpoint,
    tokenizer_from_dict,
)
from ecra.bpe_pipeline import main as bpe_train_main
from ecra.cli import main as ecra_cli_main

ARTIFACT_ROOT = Path(__file__).resolve().parent.parent / ".test-artifacts"
ARTIFACT_ROOT.mkdir(exist_ok=True)
BPE_DIR = ARTIFACT_ROOT / "bpe"
BPE_DIR.mkdir(exist_ok=True)


class BPEAlgorithmTests(unittest.TestCase):
    def test_default_stages_match_requested_rules(self):
        self.assertEqual(
            DEFAULT_BPE_STAGES,
            (BPEStage(min_freq=60, min_len=2), BPEStage(min_freq=35, min_len=3)),
        )
        self.assertEqual(
            tuple((s.min_freq, s.min_len) for s in DEFAULT_BPE_STAGES),
            ((60, 2), (35, 3)),
        )
        with self.assertRaises(ValueError):
            BPEStage(0, 2)
        with self.assertRaises(ValueError):
            BPEStage(10, 0)

    def test_character_level_then_two_default_passes(self):
        text = "abab " * 45
        tokenizer = BPETokenizer.train(text)

        # Initial vocabulary is the sorted set of characters; no special tokens.
        self.assertEqual(tokenizer.initial_vocab_size, len(set(text)))
        self.assertEqual(tokenizer.vocab[: tokenizer.initial_vocab_size], sorted(set(text)))
        self.assertEqual(len(tokenizer.stage_stats), 2)

        stage1, stage2 = tokenizer.stage_stats
        self.assertEqual(
            (stage1["min_freq"], stage1["min_len"], stage1["stage"]),
            (60, 2, 1),
        )
        self.assertEqual(
            (stage2["min_freq"], stage2["min_len"], stage2["stage"]),
            (35, 3, 2),
        )
        self.assertEqual(
            (stage1["vocab_before"], stage1["vocab_after"], stage1["merges"], stage1["added_tokens"]),
            (3, 4, 1, 1),
        )
        self.assertEqual(
            (stage2["vocab_before"], stage2["vocab_after"], stage2["merges"], stage2["added_tokens"]),
            (4, 5, 1, 1),
        )
        self.assertIn("ab", tokenizer.vocab)
        self.assertIn("abab", tokenizer.vocab)

        stage1_tokens = {m.new_token for m in tokenizer.merge_log if m.stage == 1}
        stage2_tokens = {m.new_token for m in tokenizer.merge_log if m.stage == 2}
        self.assertEqual(stage1_tokens, {"ab"})
        self.assertEqual(stage2_tokens, {"abab"})
        self.assertEqual(tokenizer.merge_log[0].count, 90)   # 2 occurrences * 45
        self.assertEqual(tokenizer.merge_log[1].count, 45)

        ab = tokenizer.token_to_id["ab"]
        space = tokenizer.token_to_id[" "]
        abab = tokenizer.token_to_id["abab"]
        self.assertEqual(tokenizer.encode("abab"), [abab])
        self.assertEqual(tokenizer.encode("ab abab"), [ab, space, abab])
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.vocab_size, 5)

    def test_min_freq_is_inclusive_and_counted_with_chunk_frequency(self):
        at_limit = BPETokenizer.train("ab" * 60, stages=(BPEStage(60, 2),))
        self.assertIn("ab", at_limit.vocab)
        self.assertEqual(len(at_limit.merges), 1)
        self.assertEqual(at_limit.merge_log[0].count, 60)

        below_limit = BPETokenizer.train("ab" * 59, stages=(BPEStage(60, 2),))
        self.assertNotIn("ab", below_limit.vocab)
        self.assertEqual(below_limit.merges, [])

        # 45 copies of the chunk "abab" contribute 90 weighted (a, b) pairs.
        weighted = BPETokenizer.train("abab " * 45, stages=(BPEStage(60, 2),))
        self.assertEqual(weighted.merge_log[0].count, 90)
        self.assertEqual(weighted.merge_log[0].new_token, "ab")

    def test_on_event_streams_live_stage_and_merge_updates(self):
        events = []
        BPETokenizer.train("abab " * 45, on_event=lambda event, payload: events.append((event, dict(payload))))
        self.assertEqual(
            [event for event, _ in events],
            ["stage_start", "merge", "stage_end", "stage_start", "merge", "stage_end"],
        )
        merges = [payload for event, payload in events if event == "merge"]
        self.assertEqual([m["token"] for m in merges], ["ab", "abab"])
        self.assertEqual([m["stage"] for m in merges], [1, 2])
        self.assertEqual([m["count"] for m in merges], [90, 45])
        self.assertEqual([m["vocab"] for m in merges], [4, 5])
        stage_ends = [payload for event, payload in events if event == "stage_end"]
        self.assertEqual([s["merges"] for s in stage_ends], [1, 1])

    def test_min_len_applies_to_the_merged_token(self):
        # Without stage 1, only character pairs exist; merged length is 2 < 3.
        no_stage1 = BPETokenizer.train("abab " * 45, stages=(BPEStage(35, 3),))
        self.assertEqual(no_stage1.merges, [])
        self.assertEqual(no_stage1.vocab, sorted(set("abab ")))

        # Stage 1 alone creates "ab" (length 2) but not "abab": its pair
        # frequency is 45 and does not pass min_freq=60.
        stage1_only = BPETokenizer.train("abab " * 45, stages=(BPEStage(60, 2),))
        self.assertIn("ab", stage1_only.vocab)
        self.assertNotIn("abab", stage1_only.vocab)

        # Stage 1 then stage 2 with the request defaults reaches "abab".
        full = BPETokenizer.train("abab " * 45)
        self.assertIn("abab", full.vocab)

    def test_unicode_roundtrip_and_unknown_characters(self):
        text = "Привет, мир!\nПривет, ECRA!\n"
        tokenizer = BPETokenizer.train(text)
        self.assertEqual(tokenizer.initial_vocab_size, len(set(text)))
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

        with self.assertRaises(ValueError):
            tokenizer.encode("😀")
        with self.assertRaises(ValueError):
            tokenizer.decode([tokenizer.vocab_size])
        with self.assertRaises(ValueError):
            BPETokenizer.train("")
        with self.assertRaises(ValueError):
            BPETokenizer.train(text, stages=())

    def test_dictionary_roundtrip_is_lossless(self):
        text = "abab " * 45 + "xy " * 100
        tokenizer = BPETokenizer.train(text)
        data = json.loads(json.dumps(tokenizer.to_dict(), ensure_ascii=False))
        restored = tokenizer_from_dict(data)
        self.assertIsInstance(restored, BPETokenizer)
        self.assertEqual(restored.to_dict(), tokenizer.to_dict())
        self.assertEqual(restored.vocab, tokenizer.vocab)
        self.assertEqual(restored.merges, tokenizer.merges)
        self.assertEqual(restored.encode(text), tokenizer.encode(text))
        self.assertEqual(restored.decode(restored.encode(text)), text)

        # Training is deterministic, including tie-breaking.
        again = BPETokenizer.train(text)
        self.assertEqual(again.to_dict(), tokenizer.to_dict())

        bad = dict(data)
        bad["merges"] = [list(m) for m in tokenizer.merges]
        left, right, new = bad["merges"][0]
        bad["merges"][0] = [(left + 1) % len(tokenizer.vocab), right, new]
        with self.assertRaises(ValueError):
            tokenizer_from_dict(bad)


class BPEPipelineTests(unittest.TestCase):
    def test_standalone_program_tokenizes_and_trains_and_checkpoint_generates(self):
        # 90 weighted ('a','b') pairs → stage 1 creates 'ab';
        # 45 ('ab','ab') pairs → stage 2 creates 'abab';
        # 'xy' repeated 100 times → stage 1 also creates 'xy'.
        text = "abab " * 45 + "xy " * 100
        self.assertEqual(len(text), 525)

        corpus_path = ARTIFACT_ROOT / f"bpe-corpus-{uuid.uuid4().hex}.txt"
        corpus_path.write_text(text, encoding="utf-8")
        self.addCleanup(corpus_path.unlink, missing_ok=True)

        out_paths = [
            BPE_DIR / "tokenizer.json",
            BPE_DIR / "tokenized_ids.json",
            BPE_DIR / "best.pt",
            BPE_DIR / "metrics.json",
        ]
        for path in out_paths:
            path.unlink(missing_ok=True)
            self.addCleanup(path.unlink, missing_ok=True)

        stdout = io.StringIO()
        stderr = io.StringIO()
        argv = [
            "--input", str(corpus_path),
            "--out", str(BPE_DIR),
            "--seq-len", "16",
            "--d", "16",
            "--layers", "1",
            "--dropout", "0.0",
            "--epochs", "2",
            "--batch-size", "8",
            "--warmup-steps", "2",
            "--eval-every", "0",
            "--patience", "5",
            "--seed", "1",
        ]
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = bpe_train_main(argv)
        self.assertEqual(code, 0, msg=stderr.getvalue())
        self.assertIn("char-level", stdout.getvalue())

        tokenizer_path, ids_path, checkpoint_path, metrics_path = out_paths
        self.assertTrue(tokenizer_path.exists())
        self.assertTrue(ids_path.exists())
        self.assertTrue(checkpoint_path.exists())
        self.assertTrue(metrics_path.exists())

        tokenizer_data = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        tokenizer = tokenizer_from_dict(tokenizer_data)
        self.assertIsInstance(tokenizer, BPETokenizer)
        self.assertEqual(tokenizer_data["type"], "bpe")
        self.assertEqual(tokenizer.vocab_size, 8)
        self.assertEqual(len(tokenizer.merges), 3)
        self.assertEqual(
            [(s["merges"], s["added_tokens"]) for s in tokenizer_data["stage_stats"]],
            [(2, 2), (1, 1)],
        )
        self.assertEqual(
            [(s["min_freq"], s["min_len"]) for s in tokenizer_data["stages"]],
            [(60, 2), (35, 3)],
        )
        self.assertIn("ab", tokenizer.vocab)
        self.assertIn("abab", tokenizer.vocab)
        self.assertIn("xy", tokenizer.vocab)

        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        self.assertEqual(ids, tokenizer.encode(text))
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual(len(ids), 290)

        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["tokenization"]["tokens"], 290)
        self.assertEqual(summary["tokenization"]["vocab_size"], 8)
        self.assertEqual(summary["tokenization"]["characters"], 525)
        self.assertEqual(summary["tokenization"]["char_alphabet"], 5)
        self.assertEqual(summary["model_config"]["vocab_size"], 8)
        self.assertEqual(summary["epochs_run"], 2)
        self.assertEqual(summary["windows"], {"train": 14, "val": 1, "test": 1})
        self.assertEqual(len(summary["history"]), 2)
        self.assertIn("loss", summary["test"])

        model, checkpoint = load_model_from_checkpoint(checkpoint_path)
        self.assertEqual(checkpoint["tokenizer"]["type"], "bpe")
        self.assertEqual(checkpoint["tokenizer"]["vocab"], tokenizer.vocab)
        self.assertIs(tokenizer_from_dict(checkpoint["tokenizer"]).__class__, BPETokenizer)

        # The existing generate CLI works with a BPE checkpoint via tokenizer_from_dict.
        gen_stdout = io.StringIO()
        gen_stderr = io.StringIO()
        gen_argv = [
            "generate",
            "--checkpoint", str(checkpoint_path),
            "--prompt", "abab xy",
            "--max-new-tokens", "4",
            "--temperature", "0",
            "--top-k", "5",
            "--seed", "1",
        ]
        with redirect_stdout(gen_stdout), redirect_stderr(gen_stderr):
            gen_code = ecra_cli_main(gen_argv)
        self.assertEqual(gen_code, 0, msg=gen_stderr.getvalue())
        generated_text = gen_stdout.getvalue()
        self.assertTrue(generated_text.startswith("abab xy"))
        self.assertGreaterEqual(len(generated_text.strip()), len("abab xy"))


if __name__ == "__main__":
    unittest.main()
