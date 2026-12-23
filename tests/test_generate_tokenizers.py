import unittest

import torch

from ecra import (
    ByteTokenizer,
    CharTokenizer,
    ECRA,
    generate,
    sample,
    tokenizer_from_dict,
)


class SampleTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_top_k_one_is_argmax_and_input_is_not_modified(self) -> None:
        logits = torch.tensor([[1.0, 3.0, 2.0, 0.0], [-1.0, -2.0, 5.0, 4.0]])
        original = logits.clone()
        out = sample(logits, temperature=1.3, top_k=1, top_p=0.9)
        torch.testing.assert_close(out, torch.tensor([1, 2]))
        torch.testing.assert_close(logits, original)

    def test_temperature_zero_is_greedy(self) -> None:
        logits = torch.tensor([[1.0, 3.0, 2.0], [4.0, 4.5, 4.0]])
        torch.testing.assert_close(
            sample(logits, temperature=0.0, top_k=1, top_p=0.5),
            torch.tensor([1, 1]),
        )

    def test_generator_makes_sampling_reproducible(self) -> None:
        logits = torch.randn(4, 13)
        g1 = torch.Generator().manual_seed(123)
        g2 = torch.Generator().manual_seed(123)
        first = sample(logits, temperature=1.1, top_k=7, top_p=0.9, generator=g1)
        second = sample(logits, temperature=1.1, top_k=7, top_p=0.9, generator=g2)
        torch.testing.assert_close(first, second)
        self.assertTrue(bool(((first >= 0) & (first < 13)).all()))

    def test_top_k_and_top_p_clamp_to_vocabulary(self) -> None:
        logits = torch.tensor([[100.0, 0.0, 0.0]])
        out = sample(logits, top_k=10_000, top_p=0.1, temperature=1.0)
        self.assertEqual(out.item(), 0)

        logits = torch.tensor([[10.0, 9.0, 0.0]])
        g = torch.Generator().manual_seed(7)
        draws = [sample(logits, top_p=0.5, generator=g).item() for _ in range(100)]
        self.assertTrue(set(draws) <= {0})

    def test_invalid_sampling_arguments(self) -> None:
        logits = torch.zeros(1, 5)
        with self.assertRaises(ValueError):
            sample(logits, temperature=-1.0)
        with self.assertRaises(ValueError):
            sample(logits, top_k=0)
        with self.assertRaises(ValueError):
            sample(logits, top_p=0.0)
        with self.assertRaises(ValueError):
            sample(logits, top_p=1.1)
        with self.assertRaises(ValueError):
            sample(torch.zeros(5))


class GenerateTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(4)
        self.model = ECRA(
            vocab_size=11, d=8, n_layers=1, dropout=0.0, seq_len=8
        )
        self.model.eval()

    def test_generate_returns_new_tokens_and_restores_mode(self) -> None:
        self.model.train()
        out = generate(
            [1, 2, 3],
            self.model,
            max_new_tokens=5,
            temperature=0.0,
            top_k=5,
            top_p=0.95,
        )
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 5)
        self.assertTrue(all(isinstance(t, int) and 0 <= t < 11 for t in out))
        self.assertTrue(self.model.training)

        self.model.eval()
        out_eval = generate(
            torch.tensor([1, 2, 3]), self.model, max_new_tokens=5, temperature=0.0
        )
        self.assertIsInstance(out_eval, list)
        self.assertFalse(self.model.training)

    def test_generation_is_reproducible_with_generator(self) -> None:
        kwargs = dict(
            max_new_tokens=6,
            temperature=1.0,
            top_k=6,
            top_p=0.95,
            seq_len=8,
        )
        g1 = torch.Generator().manual_seed(99)
        g2 = torch.Generator().manual_seed(99)
        first = generate([1, 2], self.model, generator=g1, **kwargs)
        second = generate([1, 2], self.model, generator=g2, **kwargs)
        self.assertEqual(first, second)

    def test_long_prompt_uses_only_last_seq_len_tokens(self) -> None:
        prompt = torch.randint(0, 11, (30,))
        generated = generate(
            prompt,
            self.model,
            max_new_tokens=4,
            temperature=0.0,
            seq_len=8,
        )
        expected = []
        running = prompt.tolist()
        self.model.eval()
        with torch.no_grad():
            for _ in range(4):
                window = torch.tensor([running[-8:]], dtype=torch.long)
                logits = self.model(window)[0]
                token = int(logits[0, -1].argmax().item())
                expected.append(token)
                running.append(token)
        self.assertEqual(generated, expected)

    def test_batched_generation_shape_and_prefix_not_returned(self) -> None:
        prompt = torch.tensor([[1, 2, 3], [4, 5, 6]])
        out = generate(prompt, self.model, max_new_tokens=4, temperature=0.0)
        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertEqual(out.dtype, torch.long)

        empty = generate([1, 2], self.model, max_new_tokens=0)
        self.assertEqual(empty, [])
        batched_empty = generate(prompt, self.model, max_new_tokens=0)
        self.assertEqual(tuple(batched_empty.shape), (2, 0))

    def test_invalid_generate_arguments(self) -> None:
        with self.assertRaises(ValueError):
            generate([], self.model, max_new_tokens=2)
        with self.assertRaises(ValueError):
            generate([1], self.model, max_new_tokens=-1)
        with self.assertRaises(ValueError):
            generate([1], self.model, max_new_tokens=1, repetition_penalty=0.5)
        with self.assertRaises(ValueError):
            generate([1], self.model, max_new_tokens=1, seq_len=1)


class TokenizerTests(unittest.TestCase):
    def test_byte_tokenizer_roundtrip_unicode_and_dict(self) -> None:
        tokenizer = ByteTokenizer()
        text = "Привет, мир! 😀\n"
        ids = tokenizer.encode(text)
        self.assertTrue(all(isinstance(i, int) and 0 <= i < 256 for i in ids))
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual(tokenizer.vocab_size, 256)
        self.assertEqual(tokenizer.encode(""), [])

        restored = tokenizer_from_dict(tokenizer.to_dict())
        self.assertIsInstance(restored, ByteTokenizer)
        self.assertEqual(restored.encode(text), ids)

    def test_byte_decode_replaces_invalid_utf8(self) -> None:
        tokenizer = ByteTokenizer()
        self.assertEqual(tokenizer.decode([0xFF]), "\ufffd")

    def test_char_tokenizer_roundtrip_and_unknown(self) -> None:
        text = "абв\nаб"
        tokenizer = CharTokenizer.from_text(text)
        self.assertEqual(tokenizer.vocab, sorted(set(text)))
        self.assertEqual(tokenizer.vocab_size, len(set(text)))
        ids = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(ids), text)
        self.assertEqual(tokenizer.encode(""), [])

        restored = tokenizer_from_dict(tokenizer.to_dict())
        self.assertIsInstance(restored, CharTokenizer)
        self.assertEqual(restored.encode(text), ids)

        with self.assertRaises(ValueError):
            tokenizer.encode("г")
        with self.assertRaises(ValueError):
            tokenizer.decode([999])
        with self.assertRaises(ValueError):
            CharTokenizer.from_text("")
        with self.assertRaises(ValueError):
            CharTokenizer(["ab"])
        with self.assertRaises(ValueError):
            CharTokenizer(["а", "а"])
        with self.assertRaises(ValueError):
            tokenizer_from_dict({"type": "unknown"})


if __name__ == "__main__":
    unittest.main()
