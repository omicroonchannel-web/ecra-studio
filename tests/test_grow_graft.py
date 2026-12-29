import json
import unittest
from pathlib import Path

import torch

from ecra.graft import fit_latent_bridge, shared_token_pairs
from ecra.grow import ECRA_GrowGraft, teacher_block_state
from ecra.model import ECRA
from ecra.training import load_model_from_checkpoint

ROOT = Path(__file__).resolve().parent.parent


class ProgressiveGraftTests(unittest.TestCase):
    def test_growth_adds_full_39_block_but_zero_gate_is_exactly_25(self):
        torch.manual_seed(0)
        base_ckpt = torch.load(ROOT / "saved_models/RetirBas-2.5/best.pt", map_location="cpu", weights_only=True)
        teacher_ckpt = torch.load(ROOT / "saved_models/RetirBas-3.9/best.pt", map_location="cpu", weights_only=True)
        cfg = base_ckpt["model_config"]
        base = ECRA(**cfg)
        base.load_state_dict(base_ckpt["model_state"])
        base.eval()
        grown = ECRA_GrowGraft(
            vocab_size=cfg["vocab_size"], d=cfg["d"], n_layers=cfg["n_layers"],
            dropout=cfg["dropout"], seq_len=192, kernel_sizes=tuple(cfg["kernel_sizes"]),
            dilations=tuple(cfg["dilations"]), pw_hidden_mult=cfg["pw_hidden_mult"],
            swiglu=cfg.get("swiglu", False), graft_source_layers=[0],
        )
        missing, unexpected = grown.load_state_dict(base_ckpt["model_state"], strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(all(key.startswith("grafts.0.") for key in missing))
        src_vocab = json.loads((ROOT / "saved_models/RetirBas-3.9/tokenizer.json").read_text(encoding="utf-8"))["vocab"]
        tgt_vocab = json.loads((ROOT / "saved_models/RetirBas-2.5/tokenizer.json").read_text(encoding="utf-8"))["vocab"]
        pairs = shared_token_pairs(src_vocab, tgt_vocab)
        r, r_pinv, _ = fit_latent_bridge(teacher_ckpt["model_state"]["emb.weight"], base_ckpt["model_state"]["emb.weight"], pairs)
        adapter = grown.grafts[0]
        adapter.up.weight.data.copy_(r_pinv)
        adapter.down.weight.data.copy_(r)
        adapter.block.load_state_dict(teacher_block_state(teacher_ckpt["model_state"], 0), strict=True)
        adapter.gate.data.zero_()
        grown.eval()
        self.assertEqual(grown.num_parameters(), 2050760)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15, 16, 17]])
        with torch.no_grad():
            base_logits, _ = base(ids)
            grown_logits, _ = grown(ids)
            self.assertEqual(float((base_logits - grown_logits).abs().max()), 0.0)
            adapter.gate.data.fill_(0.5)
            opened_logits, states = grown(ids)
        self.assertTrue(torch.isfinite(opened_logits).all())
        self.assertEqual(len(states), 2)
        self.assertGreater(float((opened_logits - base_logits).abs().max()), 0.0)

        tmp = ROOT / ".test-tmp" / "grow_graft_test"
        tmp.mkdir(parents=True, exist_ok=True)
        checkpoint_path = tmp / "best.pt"
        saved = dict(base_ckpt)
        saved.update(arch_variant="progressive_graft", model_state=grown.state_dict(), graft_source_layers=[0])
        torch.save(saved, checkpoint_path)
        loaded, metadata = load_model_from_checkpoint(checkpoint_path)
        self.assertEqual(loaded.num_parameters(), 2050760)
        self.assertEqual(metadata["arch_variant"], "progressive_graft")
        self.assertEqual(len(loaded.grafts), 1)


if __name__ == "__main__":
    unittest.main()
