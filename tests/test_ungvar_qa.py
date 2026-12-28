import unittest
import random
from pathlib import Path

import torch

from experiments.ungvar_qa_sft import build_items, format_prompt, load_tokenizer, normalize, token_f1
from experiments.ungvar_qa_mtp4_all import masked_mtp_loss
from experiments.ungvar_qa_strong import length_bucketed_batches

ROOT = Path(__file__).resolve().parent.parent


class UngvarQAUtilityTests(unittest.TestCase):
    def test_prompt_format_and_answer_only_mask(self):
        tokenizer = load_tokenizer(ROOT / "saved_models" / "RetirBas-2.0" / "tokenizer.json")
        record = {
            "id": "synthetic-1",
            "kind": "reading_comprehension",
            "split": "test",
            "context": "Ta curet lĺa tapkret lumiol.",
            "question": "Lĺa rjers ta curet lumiol?",
            "answer": "Ta curet lĺa tapkret lumiol.",
        }
        expected_prompt = (
            "K: Ta curet lĺa tapkret lumiol.\n"
            "Q: Lĺa rjers ta curet lumiol?\nA: "
        )
        self.assertEqual(format_prompt(record), expected_prompt)
        item = build_items([record], tokenizer)[0]
        prompt_len = len(item["prompt_ids"])
        answer_len = len(item["answer_ids"])
        self.assertEqual(len(item["targets"]), len(item["input_ids"]))
        self.assertEqual(item["n_answer_tokens"], answer_len)
        self.assertTrue(all(target == -100 for target in item["targets"][: prompt_len - 1]))
        self.assertTrue(all(target != -100 for target in item["targets"][prompt_len - 1 :]))
        self.assertEqual(item["targets"][prompt_len - 1 :], item["answer_ids"])

    def test_token_f1_and_normalization(self):
        self.assertEqual(normalize("  Aen   unx\tlous. "), "Aen unx lous.")
        self.assertEqual(token_f1("Aen unx lous.", "aen unx lous."), 1.0)
        self.assertEqual(token_f1("Aen unx", "Aen unx lous."), 0.8)
        self.assertEqual(token_f1("", ""), 1.0)
        self.assertEqual(token_f1("a b", "c d"), 0.0)

    def test_auxiliary_mtp_head_predicts_the_correct_horizon(self):
        # ids = [P, P, P, 1, 2, 3]; targets are shifted next-token targets.
        # Head +2 must read targets[t+1], i.e. ids[t+2].
        targets = torch.tensor([[-100, -100, 1, 2, 3]])
        main_logits = torch.zeros(1, 5, 6)
        second_logits = torch.full((1, 5, 6), -10.0)
        second_logits[0, 1, 1] = 10.0
        second_logits[0, 2, 2] = 10.0
        second_logits[0, 3, 3] = 10.0
        loss, per_head = masked_mtp_loss([main_logits, second_logits], targets, [0.0, 1.0])
        self.assertEqual(len(per_head), 2)
        self.assertLess(loss.item(), 1e-4)

    def test_length_bucketed_batches_cover_every_item_once_with_less_padding(self):
        lengths = [11] * 10 + [80] * 10 + [170] * 10
        batches = length_bucketed_batches(lengths, 4, random.Random(7), bucket_width=16)
        flat = [index for batch in batches for index in batch]
        self.assertEqual(sorted(flat), list(range(30)))
        self.assertEqual(len(flat), 30)
        padded = sum(max(lengths[i] for i in batch) * len(batch) for batch in batches)
        random_order = list(range(30))
        random.Random(7).shuffle(random_order)
        padded_random = sum(
            max(lengths[i] for i in random_order[start : start + 4]) * len(random_order[start : start + 4])
            for start in range(0, 30, 4)
        )
        self.assertLess(padded, padded_random)


if __name__ == "__main__":
    unittest.main()
