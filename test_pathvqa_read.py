import tempfile
import unittest
from unittest.mock import patch

import torch
from pathvqa.train_visual_selection_prefix import V1Trainer, parse_training_args
from slake.visual_selection_prefix_ablation import ABLATION_CLASSES
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


def build(mode):
    torch.random.default_generator.manual_seed(44)
    model = ABLATION_CLASSES[mode](_Base().bfloat16())
    model.install_wg("w3")
    return model


class ReadTest(unittest.TestCase):
    def test_read(self):
        torch.random.default_generator.manual_seed(42)
        batch = _batch()
        batch["pixel_values"] = batch["pixel_values"].bfloat16()
        baseline = build("c_qmap")
        expected = baseline(**batch).loss.detach()
        for mode in ("r1", "r2", "r3a", "r3b"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                parse_training_args(("--visual-prompt-mode " + mode +
                    " --wg-variant w3 --answer-90-10 --correct-loss-accumulation"
                    " --read-write-learning-rate 3e-4 --epochs 5 --save-epochs 3 4 5"
                    " --experiment-name stub --output-dir stub").split())
                model = build(mode)
                trainer = V1Trainer.__new__(V1Trainer)
                trainer.model, trainer.optimizer = model, None
                trainer.head_learning_rates = None
                trainer.read_write_learning_rate, trainer.visual_av10_learning_rate = 3e-4, 1e-4
                opt = trainer.create_optimizer()
                self.assertEqual(trainer.configured_group_learning_rates["question_reads"], 3e-4)
                loss = model(**batch).loss
                self.assertTrue(torch.equal(expected, loss.detach()))
                loss.backward()
                for head in model.question_reads:
                    active = head.gate if mode == "r1" else head.up
                    self.assertGreater(active.weight.grad.norm().item(), 0)
                opt.step()
                opt.zero_grad()
                if mode.startswith("r3"):
                    head = model.question_reads[0]
                    h, t = torch.randn(8, 1024), torch.randn(3, 2560)
                    p = torch.ones(8) / 8
                    valid = torch.tensor([True, True, False])
                    x = head(h, t, valid, p)
                    t[-1].zero_()
                    torch.testing.assert_close(x, head(h, t, valid, p))
                    t[0].neg_()
                    self.assertGreater((x - head(h, t, valid, p)).norm().item(), 0)
                model(**batch).loss.backward()
                for p in model.question_reads.parameters():
                    self.assertGreater(p.grad.norm().item(), 0)
                model.save_v1(folder)
                base = _Base().bfloat16()
                base.load_state_dict(model.base_model.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module+".AutoProcessor.from_pretrained"), patch(
                        module+".AutoModelForImageTextToText.from_pretrained", return_value=base):
                    restored = VisualSelectionPrefixInterface(folder, "stub").model
                self.assertEqual(restored.ablation_mode, mode)
                self.assertEqual(restored.wg_variant, "w3")
                torch.testing.assert_close(restored(**batch).loss, model.eval()(**batch).loss)
