"""CPU-only checks on synthetic logits. No pretrained model or dataset needed."""

import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from pathvqa.answer_supervision import answer_forward, answer_labels


class AnswerSupervisionTest(unittest.TestCase):
    def test_mask(self):
        raw = torch.tensor([-100, -100, 1, 3, 4, 2, 1])
        trimmed = answer_labels(raw, 1, 2)
        self.assertEqual(trimmed.tolist(), [-100, -100, -100, 3, 4, 2, -100])
        self.assertEqual(raw.tolist(), [-100, -100, 1, 3, 4, 2, 1])
        for invalid in ([1, 2, 1], [1, 3, 2, 2, 1], [1, 3, 4, 1],
                        [4, 3, 2, 1], [1, 3, 2, 4], [1, -100, 3, 2, 1]):
            with self.assertRaises(ValueError):
                answer_labels(torch.tensor(invalid), 1, 2)

    def test_s4(self):
        labels = torch.tensor([[-100, 1, 2, -100], [-100, 3, 1, 2]])
        logits = torch.zeros(2, 24, 5)
        logits[:, 20, 4] = 2
        logits.requires_grad_()

        def forward(**kw):
            self.assertEqual(kw, {})
            return SimpleNamespace(logits=logits)

        batch = {"labels": labels}
        base = answer_forward(forward, batch)[0]
        ce = F.cross_entropy(logits[1,20:22], torch.tensor([3,1]), reduction="none")
        a = answer_forward(forward, batch, s4="a")[0]
        b = answer_forward(forward, dict(batch, s4_open=torch.tensor([False, True])), s4="b")[0]
        torch.testing.assert_close(a, base + .45*((2*ce[0]+ce[1])/3-ce.mean()))
        torch.testing.assert_close(b, base + .15)
        diff = torch.autograd.grad(b-base,logits)[0]
        expected = torch.zeros_like(diff)
        expected[1,20,3], expected[1,20,4] = -.05, .05
        torch.testing.assert_close(diff,expected)
        closed = answer_forward(forward, dict(batch, s4_open=torch.tensor([False, False])), s4="b")[0]
        torch.testing.assert_close(closed,base)

    def test_loss_and_gradients(self):
        # Different prompt lengths, one vs four answer tokens, and right padding.
        raw = [[-100, 1, 4, 2, 1], [-100, -100, 1, 5, 3, 4, 6, 2, 1]]
        labels = pad_sequence([answer_labels(torch.tensor(r), 1, 2) for r in raw],
                              batch_first=True, padding_value=-100)
        logits = torch.cos(torch.arange(2 * 29 * 7).reshape(2, 29, 7).float()).requires_grad_()

        def synthetic(**inputs):
            self.assertNotIn("labels", inputs)
            return SimpleNamespace(logits=logits)

        batch = {"labels": labels}
        loss, _, body, stop = answer_forward(synthetic, batch)
        self.assertIn("labels", batch)
        short = F.cross_entropy(logits[0, 21:23], torch.tensor([4, 2]), reduction="none")
        long = F.cross_entropy(logits[1, 22:27], torch.tensor([5, 3, 4, 6, 2]), reduction="none")
        expected_body = (short[0] + long[:4].mean()) / 2
        expected_stop = (short[-1] + long[-1]) / 2
        expected = 0.9 * expected_body + 0.1 * expected_stop
        torch.testing.assert_close(body, expected_body)
        torch.testing.assert_close(stop, expected_stop)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, logits)[0],
                                   torch.autograd.grad(expected, logits)[0])
        for i, ce in enumerate([short, long]):
            one = lambda **inputs: SimpleNamespace(logits=logits[i:i + 1])
            single, *_ = answer_forward(one, {"labels": labels[i:i + 1]})
            torch.testing.assert_close(single, 0.9 * ce[:-1].mean() + 0.1 * ce[-1])
        with self.assertRaises(ValueError):
            answer_forward(synthetic, {"labels": labels[:, :-1]})


if __name__ == "__main__":
    unittest.main()
