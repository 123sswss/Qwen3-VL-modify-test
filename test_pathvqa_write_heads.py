"""Synthetic D-series gradient, budget and checkpoint tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pathvqa.train_visual_selection_prefix import V1Trainer, construct_with_v0_initialization_audit
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from slake.visual_selection_write_heads import TOTALS, install_head
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class WriteHeadTest(unittest.TestCase):
    def test_suite(self):
        for variant, total in TOTALS.items():
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                torch.random.default_generator.manual_seed(44)
                model = construct_with_v0_initialization_audit(_Base(), 44, Path(directory))
                batch = _batch()
                model.diagnostic_probe = {}
                with torch.no_grad():
                    model(**batch)
                original = model.diagnostic_probe["shift"]
                state = torch.random.get_rng_state()
                install_head(model, variant)
                self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                self.assertEqual(sum(model._audit_parameters().values()), total)
                trainer = V1Trainer.__new__(V1Trainer)
                trainer.model, trainer.optimizer = model, None
                trainer.head_learning_rates = None
                trainer.read_write_learning_rate, trainer.visual_av10_learning_rate = 3e-4, 1e-4
                opt = trainer.create_optimizer()
                for group in opt.param_groups:
                    if group["group_name"] in ("value_projection", "prefix_output", "interaction"):
                        self.assertEqual(group["lr"], 3e-4)
                for step in range(2):
                    opt.zero_grad()
                    model(**batch).loss.backward()
                    if step == 0 and variant == "d2":
                        self.assertTrue(torch.equal(original, model.diagnostic_probe["shift"]))
                    for name, p in model.named_parameters():
                        if p.requires_grad:
                            self.assertTrue(torch.isfinite(p.grad).all(), name)
                            if step:
                                self.assertGreater(p.grad.norm().item(), 0, name)
                    opt.step()
                model.save_v1(directory)
                base = _Base()
                base.load_state_dict(model.base_model.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module + ".AutoProcessor.from_pretrained"), patch(
                    module + ".AutoModelForImageTextToText.from_pretrained", return_value=base
                ):
                    restored = VisualSelectionPrefixInterface(directory, "stub").model
                restored.diagnostic_probe = {}
                with torch.no_grad():
                    for m in (model, restored):
                        m(**batch)
                self.assertTrue(torch.equal(model.diagnostic_probe["shift"], restored.diagnostic_probe["shift"]))
