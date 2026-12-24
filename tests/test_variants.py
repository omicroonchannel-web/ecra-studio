import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from ecra import ECRA_MTP_RMSNorm, RMSNorm, load_model_from_checkpoint

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / ".test-artifacts"


class MTPRMSNormVariantTests(unittest.TestCase):
    def test_rmsnorm_and_three_mtp_heads(self):
        torch.manual_seed(1)
        model = ECRA_MTP_RMSNorm(
            vocab_size=31,
            d=16,
            n_layers=2,
            dropout=0.1,
            seq_len=8,
            mtp_heads=3,
        )
        self.assertEqual(sum(isinstance(module, RMSNorm) for module in model.modules()), 3)
        self.assertEqual(model.n_heads, 3)
        self.assertIs(model.head.weight, model.emb.weight)
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
        model.eval()
        logits_list, states = model.forward_all_heads(tokens)
        self.assertEqual(len(logits_list), 3)
        self.assertTrue(all(tuple(logits.shape) == (2, 4, 31) for logits in logits_list))
        self.assertEqual(len(states), 2)
        main, _ = model(tokens)
        torch.testing.assert_close(main, logits_list[0])

    def test_variant_checkpoint_round_trip(self):
        torch.manual_seed(2)
        model = ECRA_MTP_RMSNorm(
            vocab_size=31,
            d=16,
            n_layers=1,
            dropout=0.0,
            seq_len=8,
            mtp_heads=3,
        )
        ARTIFACT_DIR.mkdir(exist_ok=True)
        path = ARTIFACT_DIR / "test_variant_roundtrip.pt"
        torch.save(
            {
                "arch_variant": "mtp_rmsnorm",
                "model_config": asdict(model.config),
                "model_state": model.state_dict(),
                "mtp_n_heads": 3,
                "mtp_loss_weights": [1.0, 0.5, 0.25],
                "tokenizer": {"type": "dummy"},
            },
            path,
        )
        try:
            loaded, checkpoint = load_model_from_checkpoint(path)
        finally:
            path.unlink(missing_ok=True)
        self.assertIsInstance(loaded, ECRA_MTP_RMSNorm)
        self.assertEqual(loaded.n_heads, 3)
        self.assertEqual(checkpoint["arch_variant"], "mtp_rmsnorm")
        tokens = torch.tensor([[1, 2, 3, 4]])
        model.eval()
        loaded.eval()
        expected, _ = model(tokens)
        actual, _ = loaded(tokens)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
