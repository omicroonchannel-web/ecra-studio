import math
import unittest

import torch

from experiments import pre3bench


class UniformModel(torch.nn.Module):
    def __init__(self, vocab: int = 798):
        super().__init__()
        self.vocab = vocab

    def forward(self, inputs):
        return torch.zeros(inputs.shape[0], inputs.shape[1], self.vocab), []


class Pre3BenchTests(unittest.TestCase):
    def test_heldout_tasks_and_uniform_bpc_math(self):
        ids, text = pre3bench.load_stream()
        line_pairs, word_pairs = pre3bench.line_examples(text)
        self.assertEqual(len(text), 40257)
        self.assertEqual(len(line_pairs), 691)
        self.assertEqual(len(word_pairs), 763)
        # A uniform model must yield exactly log2(V) bits per predicted token.
        token_ids = ids[:130]
        from ecra.bpe import BPETokenizer
        import json
        from pathlib import Path
        tokenizer = BPETokenizer.from_dict(
            json.loads((Path(__file__).resolve().parent.parent / "saved_models/RetirBas-2.0/tokenizer.json").read_text(encoding="utf-8"))
        )
        chars = len(tokenizer.decode(token_ids))
        bpc = pre3bench.raw_stream_bpc(UniformModel(), token_ids, chars, window=128)
        expected = (len(token_ids) - 1) * math.log(798) / math.log(2) / chars
        self.assertAlmostEqual(bpc, expected, places=5)


if __name__ == "__main__":
    unittest.main()
