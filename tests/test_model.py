import io
import math
import unittest
from dataclasses import asdict

import torch
import torch.nn.functional as F

from ecra import (
    CausalDWConv1d,
    ECRA,
    ECRAConfig,
    ECRAState,
    expected_parameter_count,
)


class ModelShapeAndContractTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_shapes_dtypes_and_states(self) -> None:
        model = ECRA(vocab_size=37, d=16, n_layers=2, dropout=0.0, seq_len=16)
        x = torch.randint(0, 37, (2, 9))
        model.eval()
        logits, states = model(x)

        self.assertEqual(tuple(logits.shape), (2, 9, 37))
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(len(states), 2)
        for state in states:
            self.assertIsInstance(state, ECRAState)
            self.assertIsInstance(state.h, torch.Tensor)
            self.assertEqual(tuple(state.h.shape), (1, 2, 16))
            self.assertEqual(state.h.dtype, torch.float32)
            self.assertEqual(len(state.conv_caches), 3)
            self.assertEqual(
                [cache.shape[-1] for cache in state.conv_caches],
                [(3 - 1) * 1, (5 - 1) * 2, (9 - 1) * 4],
            )
            for cache in state.conv_caches:
                self.assertEqual(tuple(cache.shape), (2, 16, cache.shape[-1]))

    def test_weight_tying_and_state_dict_roundtrip(self) -> None:
        model = ECRA(vocab_size=41, d=16, n_layers=2, dropout=0.1, seq_len=16)
        self.assertIs(model.head.weight, model.emb.weight)
        self.assertEqual(model.head.weight.data_ptr(), model.emb.weight.data_ptr())
        self.assertTrue(model.head.weight.requires_grad)

        x = torch.randint(0, 41, (2, 10))
        logits, _ = model(x)
        loss = logits.float().pow(2).mean()
        loss.backward()

        before = model.emb.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        optimizer.step()
        self.assertIs(model.head.weight, model.emb.weight)
        self.assertFalse(torch.equal(before, model.emb.weight.detach()))
        self.assertTrue(
            torch.equal(model.head.weight.detach(), model.emb.weight.detach())
        )

        state_dict = model.state_dict()
        self.assertEqual(
            state_dict["head.weight"].data_ptr(), state_dict["emb.weight"].data_ptr()
        )
        buffer = io.BytesIO()
        torch.save(state_dict, buffer)
        buffer.seek(0)
        loaded_sd = torch.load(buffer, weights_only=True)

        other = ECRA(**asdict(model.config))
        other.load_state_dict(loaded_sd)
        self.assertIs(other.head.weight, other.emb.weight)
        model.eval()
        other.eval()
        with torch.no_grad():
            torch.testing.assert_close(other(x)[0], model(x)[0], atol=1e-6, rtol=1e-5)

    def test_parameter_formula_matches_actual_parameters(self) -> None:
        default_model = ECRA(vocab_size=256, d=64, n_layers=2)
        self.assertEqual(default_model.num_parameters(), 102_406)
        self.assertEqual(default_model.num_parameters(), sum(p.numel() for p in default_model.parameters()))

        cases = [
            dict(vocab_size=256, d=64, n_layers=2),
            dict(vocab_size=50, d=32, n_layers=1, kernel_sizes=(3, 5), dilations=(1, 2), pw_hidden_mult=3),
            dict(vocab_size=500, d=96, n_layers=3, kernel_sizes=(3, 5, 9, 11), dilations=(1, 2, 4, 8)),
            dict(vocab_size=17, d=8, n_layers=4, kernel_sizes=(5,), dilations=(2,), pw_hidden_mult=1),
            dict(vocab_size=64, d=32, n_layers=2, swiglu=True, kernel_sizes=(3, 5, 9, 15), dilations=(1, 2, 4, 8)),
        ]
        for kwargs in cases:
            model = ECRA(**kwargs)
            expected = expected_parameter_count(ECRAConfig(**kwargs))
            self.assertEqual(model.num_parameters(), expected, msg=str(kwargs))

    def test_initial_cross_entropy_is_close_to_ln_vocab(self) -> None:
        torch.manual_seed(7)
        vocab = 64
        model = ECRA(vocab_size=vocab, d=32, n_layers=1, dropout=0.0, seq_len=65)
        model.eval()
        x = torch.randint(0, vocab, (4, 65))
        with torch.no_grad():
            logits, _ = model(x)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, vocab), x[:, 1:].reshape(-1)
            ).item()
        self.assertAlmostEqual(loss, math.log(vocab), delta=0.05)

    def test_default_dropout_only_affects_training_mode(self) -> None:
        model = ECRA(vocab_size=19, d=16, n_layers=1, dropout=0.5, seq_len=12)
        x = torch.randint(0, 19, (2, 12))
        model.eval()
        with torch.no_grad():
            first = model(x)[0]
            second = model(x)[0]
        torch.testing.assert_close(first, second, atol=0.0, rtol=0.0)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            ECRA(vocab_size=10, kernel_sizes=(3, 5), dilations=(1,))
        with self.assertRaises(ValueError):
            ECRAConfig(vocab_size=10, d=8, n_layers=0)
        with self.assertRaises(ValueError):
            ECRAConfig(vocab_size=10, seq_len=1)
        with self.assertRaises(ValueError):
            ECRAConfig(vocab_size=10, dropout=1.0)

        model = ECRA(vocab_size=20, d=8, n_layers=2)
        with self.assertRaises(ValueError):
            model(torch.zeros(5, dtype=torch.long))
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 0), dtype=torch.long))
        with self.assertRaises(TypeError):
            model(torch.zeros((1, 4), dtype=torch.float32))
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 4), dtype=torch.long), states=[None])
        valid_states = model(torch.zeros((1, 4), dtype=torch.long))[1]
        with self.assertRaises(TypeError):
            model(torch.zeros((1, 1), dtype=torch.long), states=[valid_states[0].h, valid_states[1]])

        cfg = ECRAConfig(vocab_size=10, kernel_sizes=[3, 5], dilations=[1, 2])
        self.assertEqual(cfg.kernel_sizes, (3, 5))
        self.assertEqual(cfg.dilations, (1, 2))

    def test_causal_dw_conv_matches_naive_left_padding(self) -> None:
        torch.manual_seed(3)
        conv = CausalDWConv1d(8, kernel_size=5, dilation=2)
        conv.eval()
        x = torch.randn(2, 11, 8)
        with torch.no_grad():
            y_cached, _ = conv(x)
            padded = F.pad(x.transpose(1, 2), (conv.pad, 0))
            y_naive = conv.conv(padded).transpose(1, 2)
        torch.testing.assert_close(y_cached, y_naive, atol=1e-6, rtol=1e-5)


class ModelCausalityTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)

    def test_future_perturbation_does_not_change_earlier_logits(self) -> None:
        model = ECRA(vocab_size=23, d=16, n_layers=2, dropout=0.0, seq_len=24)
        model.eval()
        x = torch.randint(0, 23, (2, 20))
        cut = 10
        with torch.no_grad():
            base = model(x)[0]
        changed_input = x.clone()
        changed_input[:, cut:] = (changed_input[:, cut:] + 5) % 23
        with torch.no_grad():
            changed = model(changed_input)[0]

        torch.testing.assert_close(base[:, :cut], changed[:, :cut], atol=1e-6, rtol=1e-5)
        self.assertGreater(
            (base[:, cut:] - changed[:, cut:]).abs().max().item(), 1e-6
        )

    def test_gradient_does_not_reach_future_embeddings(self) -> None:
        model = ECRA(vocab_size=23, d=16, n_layers=2, dropout=0.0, seq_len=20)
        captured = {}

        def hook(_module, _inputs, output):
            captured["emb"] = output

        handle = model.emb.register_forward_hook(hook)
        x = torch.randint(0, 23, (1, 16))
        logits, _ = model(x)
        handle.remove()

        score_position = 6
        captured["emb"].retain_grad()
        model.zero_grad(set_to_none=True)
        logits[0, score_position].sum().backward()

        grad = captured["emb"].grad
        self.assertIsNotNone(grad)
        assert grad is not None
        self.assertEqual(grad[:, score_position + 1 :, :].abs().max().item(), 0.0)
        self.assertGreater(grad[:, : score_position + 1, :].abs().sum().item(), 0.0)


class ModelStreamingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2)

    def test_chunked_forward_matches_full_forward(self) -> None:
        model = ECRA(vocab_size=29, d=16, n_layers=2, dropout=0.0, seq_len=32)
        model.eval()
        ids = torch.randint(0, 29, (3, 23))
        chunks = [1, 2, 5, 1, 7, 4, 3]

        with torch.no_grad():
            full_logits, full_states = model(ids)
            state = None
            parts = []
            position = 0
            for size in chunks:
                chunk_logits, state = model(ids[:, position : position + size], state)
                parts.append(chunk_logits)
                position += size
            streamed_logits = torch.cat(parts, dim=1)

            torch.testing.assert_close(streamed_logits, full_logits, atol=1e-4, rtol=1e-4)
            for chunked_state, full_state in zip(state, full_states):
                torch.testing.assert_close(chunked_state.h, full_state.h, atol=1e-4, rtol=1e-4)
                self.assertEqual(len(chunked_state.conv_caches), len(full_state.conv_caches))
                for chunk_cache, full_cache in zip(chunked_state.conv_caches, full_state.conv_caches):
                    torch.testing.assert_close(chunk_cache, full_cache, atol=1e-5, rtol=1e-5)

            next_token = torch.randint(0, 29, (3, 1))
            full_extended_logits, _ = model(torch.cat((ids, next_token), dim=1))
            continued_logits, _ = model(next_token, full_states)
            torch.testing.assert_close(
                continued_logits, full_extended_logits[:, -1:, :], atol=1e-4, rtol=1e-4
            )


if __name__ == "__main__":
    unittest.main()
