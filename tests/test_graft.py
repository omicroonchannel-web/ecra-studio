import json
import unittest
from pathlib import Path

import torch

from ecra.graft import graft_state_dicts, shared_token_pairs
from ecra.model import ECRA

ROOT = Path(__file__).resolve().parent.parent


class SpectralGraftTests(unittest.TestCase):
    def test_graft_produces_exact_2_5_shape_with_teacher_weights_embedded(self):
        source = torch.load(ROOT / "saved_models/RetirBas-3.9/best.pt", map_location="cpu", weights_only=True)
        target = torch.load(ROOT / "saved_models/RetirBas-2.5/best.pt", map_location="cpu", weights_only=True)
        src_vocab = json.loads((ROOT / "saved_models/RetirBas-3.9/tokenizer.json").read_text(encoding="utf-8"))["vocab"]
        tgt_vocab = json.loads((ROOT / "saved_models/RetirBas-2.5/tokenizer.json").read_text(encoding="utf-8"))["vocab"]

        self.assertEqual(len(shared_token_pairs(src_vocab, tgt_vocab)), 704)
        grafted, report = graft_state_dicts(
            source["model_state"], target["model_state"], src_vocab, tgt_vocab, alpha=0.2
        )
        self.assertEqual(set(grafted), set(target["model_state"]))
        for key in target["model_state"]:
            self.assertEqual(tuple(grafted[key].shape), tuple(target["model_state"][key].shape), key)
            self.assertTrue(torch.isfinite(grafted[key]).all(), key)
        self.assertEqual(report.source_blocks, 4)
        self.assertEqual(report.target_blocks, 1)
        self.assertEqual(report.target_parameter_count, 188355)
        self.assertEqual(report.bridge_shape, [96, 384])
        self.assertEqual(len(report.grafted_tensors), 13)
        # The bridge touches blocks, never the tokenizer interface/normalisation.
        self.assertTrue(torch.equal(grafted["emb.weight"], target["model_state"]["emb.weight"]))
        self.assertTrue(torch.equal(grafted["ln.weight"], target["model_state"]["ln.weight"]))
        # A teacher contribution is genuinely present at alpha > 0.
        self.assertFalse(torch.equal(grafted["blocks.0.pw2.weight"], target["model_state"]["blocks.0.pw2.weight"]))
        model = ECRA(vocab_size=969, d=96, n_layers=1, dropout=0.15, seq_len=128)
        model.load_state_dict(grafted, strict=True)
        self.assertEqual(model.num_parameters(), 188355)


if __name__ == "__main__":
    unittest.main()
