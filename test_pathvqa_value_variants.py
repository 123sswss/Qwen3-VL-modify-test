"""Synthetic E-series gradient, budget and checkpoint tests."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pathvqa.train_visual_selection_prefix import V1Trainer, construct_with_v0_initialization_audit
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from slake.visual_selection_prefix import VALUE_TOTALS
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class ValueVariantTest(unittest.TestCase):
    def test_suite(self):
        for variant, total in VALUE_TOTALS.items():
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as directory:
                torch.random.default_generator.manual_seed(44)
                model = construct_with_v0_initialization_audit(_Base(), 44, Path(directory))
                batch = _batch()
                model.diagnostic_probe = {}
                with torch.no_grad():
                    model(**batch)
                original = model.diagnostic_probe["shift"]
                state = torch.random.get_rng_state()
                model.install_value_variant(variant)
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
                    if step == 0:
                        self.assertFalse(torch.equal(original, model.diagnostic_probe["shift"]))
                        self.assertEqual(hasattr(model,"interaction"),variant == "e0b")
                        self.assertEqual(model.diagnostic_probe["summary5"].shape[-1],
                                         1024 if variant == "e4b" else 2560)
                    for name, p in model.named_parameters():
                        if p.requires_grad:
                            self.assertTrue(torch.isfinite(p.grad).all(), name)
                            # Shared bias shifts every token's pooling logit equally.
                            if step and name != "question_norm.bias":
                                self.assertGreater(p.grad.norm().item(), 0, name)
                    opt.step()
                with torch.no_grad():
                    model.diagnostic_capture_features = True
                    model(**batch)
                    probe = model.diagnostic_probe
                    features = probe["features"]
                    u = model._question_summary(*model._question_embeddings(
                        batch["question_source_ids"], batch["question_source_mask"]))
                    for i,l in enumerate((5,11,17)):
                        h = features[l].float()
                        q = model.query_heads[i](u)
                        k = model.key_heads[i](model.key_norms[i](h))
                        a = ((q @ k.T) / 128**.5).softmax(-1)
                        v = h if variant == "e4b" else features["value"].float()
                        if variant != "e4b":
                            a = a.view(1,-1,4).sum(-1)
                        z = a @ torch.nn.functional.layer_norm(v,(v.size(1),),eps=1e-6)
                        torch.testing.assert_close(z,probe[f"summary{l}"])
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
