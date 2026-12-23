import math
import unittest

import torch
import torch.nn.functional as F

from ecra import (
    TrainConfig,
    learning_rate_at_step,
    make_windows,
    pad_batch,
    sequence_loss,
    split_contiguous,
)


class DataTests(unittest.TestCase):
    def test_contiguous_split_preserves_order_and_boundaries(self) -> None:
        ids = list(range(100))
        train, val, test = split_contiguous(ids, (0.8, 0.1, 0.1))
        self.assertEqual((len(train), len(val), len(test)), (80, 10, 10))
        self.assertEqual(train + val + test, ids)
        self.assertEqual(train, ids[:80])
        self.assertEqual(val, ids[80:90])
        self.assertEqual(test, ids[90:])

        with self.assertRaises(ValueError):
            split_contiguous(ids, (0.8, 0.1))
        with self.assertRaises(ValueError):
            split_contiguous(ids, (0.8, 0.2, 0.1))
        with self.assertRaises(ValueError):
            split_contiguous(ids, (1.2, -0.1, -0.1))

    def test_make_windows_includes_last_complete_window(self) -> None:
        ids = list(range(256))
        windows = make_windows(ids, 128)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0], ids[:128])
        self.assertEqual(windows[1], ids[128:256])

        windows = make_windows(list(range(130)), 128)
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0], list(range(128)))

        windows = make_windows(list(range(130)), 128, stride=1)
        self.assertEqual(len(windows), 3)
        self.assertEqual(windows[-1], list(range(2, 130)))

        self.assertEqual(make_windows(list(range(127)), 128), [])
        with self.assertRaises(ValueError):
            make_windows(ids, 1)
        with self.assertRaises(ValueError):
            make_windows(ids, 16, stride=0)

    def test_pad_batch_pads_only_on_the_right(self) -> None:
        tokens, lengths = pad_batch([[4, 5, 6], [7, 8]], pad_id=0)
        torch.testing.assert_close(tokens, torch.tensor([[4, 5, 6], [7, 8, 0]]))
        torch.testing.assert_close(lengths, torch.tensor([3, 2]))
        self.assertEqual(tokens.dtype, torch.long)
        with self.assertRaises(ValueError):
            pad_batch([])
        with self.assertRaises(ValueError):
            pad_batch([[1]])


class LossTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)

    def test_loss_ignores_right_padding_and_matches_manual_value(self) -> None:
        logits = torch.randn(2, 5, 7, requires_grad=True)
        targets = torch.tensor([[1, 2, 3, 4, 5], [6, 1, 0, 0, 0]])
        lengths = torch.tensor([5, 3])

        loss = sequence_loss(logits, targets, lengths)
        manual_logits = torch.cat((logits[0, :4], logits[1, :2]), dim=0)
        manual_targets = torch.cat((targets[0, 1:5], targets[1, 1:3]), dim=0)
        manual = F.cross_entropy(manual_logits, manual_targets)
        torch.testing.assert_close(loss, manual)

        summed = sequence_loss(logits, targets, lengths, reduction="sum")
        torch.testing.assert_close(summed, manual * 6.0)

        changed = logits.detach().clone()
        changed[1, 2:] = torch.randn_like(changed[1, 2:]) * 100.0
        changed_loss = sequence_loss(changed, targets, lengths)
        torch.testing.assert_close(changed_loss, loss.detach())

        loss.backward()
        self.assertIsNotNone(logits.grad)
        assert logits.grad is not None
        self.assertEqual(logits.grad[1, 2:].abs().max().item(), 0.0)

    def test_loss_without_lengths_uses_all_internal_transitions(self) -> None:
        logits = torch.randn(2, 5, 7)
        targets = torch.randint(0, 7, (2, 5))
        loss = sequence_loss(logits, targets)
        manual = F.cross_entropy(logits[:, :-1].reshape(-1, 7), targets[:, 1:].reshape(-1))
        torch.testing.assert_close(loss, manual)

    def test_loss_rejects_bad_shapes_and_empty_masks(self) -> None:
        logits = torch.randn(1, 4, 7)
        with self.assertRaises(ValueError):
            sequence_loss(logits, torch.tensor([[1, 2, 3]]))
        with self.assertRaises(ValueError):
            sequence_loss(logits[:, :1], torch.tensor([[1]]))
        with self.assertRaises(ValueError):
            sequence_loss(logits, torch.tensor([[1, 2, 3, -100]]), lengths=torch.tensor([1]))
        with self.assertRaises(ValueError):
            sequence_loss(logits, torch.tensor([[1, 2, 3, 4]]), torch.tensor([1]))
        with self.assertRaises(ValueError):
            sequence_loss(logits, torch.tensor([[1, 2, 3, 4]]), reduction="none")


class ScheduleAndConfigTests(unittest.TestCase):
    def test_warmup_then_cosine_to_min_lr(self) -> None:
        base = 0.3
        total = 10
        warmup = 4
        ratio = 0.1
        values = [
            learning_rate_at_step(step, total, base, warmup_steps=warmup, min_lr_ratio=ratio)
            for step in range(total)
        ]
        for step in range(warmup):
            self.assertAlmostEqual(values[step], base * (step + 1) / warmup)
        self.assertAlmostEqual(values[warmup], base * ratio + (base - base * ratio) * 0.5 * (1 + math.cos(math.pi / 6)))
        self.assertAlmostEqual(values[-1], base * ratio)
        for earlier, later in zip(values[warmup:], values[warmup + 1 :]):
            self.assertGreaterEqual(earlier, later)

        # Warmup longer than training is clipped; the last step reaches base_lr.
        clipped = [learning_rate_at_step(s, 5, base, warmup_steps=100) for s in range(5)]
        self.assertAlmostEqual(clipped[0], base / 5)
        self.assertAlmostEqual(clipped[-1], base)

        with self.assertRaises(ValueError):
            learning_rate_at_step(10, total, base)
        with self.assertRaises(ValueError):
            learning_rate_at_step(0, 0, base)

    def test_train_config_validation(self) -> None:
        self.assertEqual(TrainConfig().lr, 3e-4)
        self.assertEqual(TrainConfig().betas, (0.9, 0.95))
        with self.assertRaises(ValueError):
            TrainConfig(epochs=0)
        with self.assertRaises(ValueError):
            TrainConfig(patience=0)
        with self.assertRaises(ValueError):
            TrainConfig(eval_every=0)
        with self.assertRaises(ValueError):
            TrainConfig(betas=(0.9,))


if __name__ == "__main__":
    unittest.main()
