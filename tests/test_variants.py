import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from ecra import ECRA_MTP_RMSNorm, ECRA_MTP_RMSNormLayerScale, RMSNorm, load_model_from_checkpoint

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

    def test_layer_scale_variant_warms_from_base_and_loads(self):
        torch.manual_seed(3)
        base = ECRA_MTP_RMSNorm(
            vocab_size=31, d=16, n_layers=2, dropout=0.0, seq_len=8, mtp_heads=3,
        )
        scaled = ECRA_MTP_RMSNormLayerScale(
            vocab_size=31, d=16, n_layers=2, dropout=0.0, seq_len=8, mtp_heads=3,
        )
        self.assertEqual(
            scaled.num_parameters() - base.num_parameters(),
            2 * 16 * 2,
        )
        loaded = scaled.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(loaded.unexpected_keys, [])
        self.assertEqual(len(loaded.missing_keys), 4)
        base.eval()
        scaled.eval()
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
        base_logits, _ = base.forward_all_heads(tokens)
        scaled_logits, _ = scaled.forward_all_heads(tokens)
        for expected, actual in zip(base_logits, scaled_logits):
            torch.testing.assert_close(actual, expected)

        ARTIFACT_DIR.mkdir(exist_ok=True)
        path = ARTIFACT_DIR / "test_layerscale_roundtrip.pt"
        torch.save(
            {
                "arch_variant": "mtp_rmsnorm_layerscale",
                "model_config": asdict(scaled.config),
                "model_state": scaled.state_dict(),
                "mtp_n_heads": 3,
                "tokenizer": {"type": "dummy"},
            },
            path,
        )
        try:
            restored, checkpoint = load_model_from_checkpoint(path)
        finally:
            path.unlink(missing_ok=True)
        self.assertIsInstance(restored, ECRA_MTP_RMSNormLayerScale)
        self.assertEqual(checkpoint["arch_variant"], "mtp_rmsnorm_layerscale")
        restored.eval()
        actual, _ = restored(tokens)
        torch.testing.assert_close(actual, scaled_logits[0])

    def test_stronger_conv_swiglu_layerscale_variant_loads(self):
        torch.manual_seed(4)
        model = ECRA_MTP_RMSNormLayerScale(
            vocab_size=31,
            d=16,
            n_layers=2,
            dropout=0.0,
            seq_len=8,
            kernel_sizes=(3, 5, 9, 15),
            dilations=(1, 2, 4, 8),
            mtp_heads=3,
            swiglu=True,
        )
        self.assertTrue(model.config.swiglu)
        self.assertEqual(len(model.blocks[0].dw), 4)
        self.assertIn("blocks.0.conv_scale", model.state_dict())
        tokens = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
        model.eval()
        logits_list, _ = model.forward_all_heads(tokens)
        self.assertEqual(len(logits_list), 3)
        self.assertTrue(all(tuple(logits.shape) == (2, 4, 31) for logits in logits_list))

        ARTIFACT_DIR.mkdir(exist_ok=True)
        path = ARTIFACT_DIR / "test_strong_conv_roundtrip.pt"
        torch.save(
            {
                "arch_variant": "mtp_rmsnorm_layerscale",
                "model_config": asdict(model.config),
                "model_state": model.state_dict(),
                "mtp_n_heads": 3,
                "tokenizer": {"type": "dummy"},
            },
            path,
        )
        try:
            restored, checkpoint = load_model_from_checkpoint(path)
        finally:
            path.unlink(missing_ok=True)
        self.assertIsInstance(restored, ECRA_MTP_RMSNormLayerScale)
        self.assertTrue(restored.config.swiglu)
        restored.eval()
        actual, _ = restored(tokens)
        torch.testing.assert_close(actual, logits_list[0])


if __name__ == "__main__":
    unittest.main()
