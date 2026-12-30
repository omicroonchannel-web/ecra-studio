import tempfile
import unittest
from pathlib import Path

import torch

from ecra.highe import ECRA_HighE, GLOBAL_KERNELS, LOCAL_KERNELS
from ecra.training import load_model_from_checkpoint


class HighEExtremeConvTests(unittest.TestCase):
    def test_highe_is_pure_two_stage_convolution_with_full_context_bank(self):
        self.assertEqual(LOCAL_KERNELS, (3, 5, 9, 17, 33))
        self.assertEqual(GLOBAL_KERNELS, (65, 129, 193))
        model = ECRA_HighE(vocab_size=128, d=96, n_layers=1, mtp_heads=4, seq_len=32)
        model.eval()
        keys = model.state_dict().keys()
        self.assertFalse(any("gru" in key for key in keys))
        self.assertEqual(len(model.blocks[0].stages), 2)
        self.assertEqual(len(model.blocks[0].stages[0].dw), 5)
        self.assertEqual(len(model.blocks[0].stages[1].dw), 3)
        self.assertEqual(model.blocks[0].stages[1].dw[-1].kernel_size, 193)
        self.assertEqual(model.highe["full_context_kernel"], 193)
        x = torch.randint(0, 128, (2, 32))
        with torch.no_grad():
            logits, states = model.forward_all_heads(x)
        self.assertEqual(len(logits), 4)
        self.assertEqual(tuple(logits[0].shape), (2, 32, 128))
        self.assertEqual(len(states), 1)
        self.assertEqual(states[0].conv_caches, ())

        full4 = ECRA_HighE(vocab_size=798, d=384, n_layers=4, mtp_heads=4)
        self.assertEqual(full4.num_parameters(), 9035168)
        full6 = ECRA_HighE(vocab_size=798, d=384, n_layers=6, mtp_heads=4)
        self.assertEqual(full6.num_parameters(), 12939696)

    def test_highe_checkpoint_loader_branch(self):
        model = ECRA_HighE(vocab_size=128, d=96, n_layers=1, mtp_heads=4, seq_len=32)
        with tempfile_workspace() as tmp:
            checkpoint = {
                "format_version": 1,
                "arch_variant": "highe",
                "model_config": model.config.__dict__,
                "model_state": model.state_dict(),
                "mtp_n_heads": 4,
            }
            path = tmp / "best.pt"
            torch.save(checkpoint, path)
            loaded, metadata = load_model_from_checkpoint(path)
        self.assertEqual(metadata["arch_variant"], "highe")
        self.assertEqual(loaded.num_parameters(), model.num_parameters())
        self.assertIsInstance(loaded, ECRA_HighE)


class tempfile_workspace:
    """A small workspace-local context manager (system temp is ACL-restricted here)."""

    def __init__(self):
        self.path = Path(__file__).resolve().parent.parent / ".test-tmp" / "highe_test"

    def __enter__(self):
        self.path.mkdir(parents=True, exist_ok=True)
        return self.path

    def __exit__(self, *exc):
        return False


if __name__ == "__main__":
    unittest.main()
