"""Exercise V1 and C1 with synthetic CPU features and a stub backbone."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from pathvqa.train_visual_selection_prefix import V1Trainer, construct_with_v0_initialization_audit
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from test_visual_selection_offset import _Base as StubBase
from test_visual_selection_prefix_direct import _batch


class CosineTest(unittest.TestCase):
    def setUp(self):
        torch.random.default_generator.manual_seed(44)
        self.inputs = (torch.randn(2, 4, 2560), torch.ones(2, 4, dtype=torch.bool),
                       torch.tensor([[1, 2, 4], [1, 4, 4]]))
        self.features = {layer: torch.randn(24, 1024) for layer in (5, 11, 17)}
        self.features["value"] = torch.randn(6, 2560)

    def test_patch_scores_and_gradients(self):
        for cosine in (False, True):
            model = VisualSelectionPrefixModel(StubBase(), cosine_qk=cosine)
            model._features = self.features
            scales = torch.tensor([4., 12., 24.])
            if cosine:
                torch.testing.assert_close(model.cosine_scales(), torch.full((3,), math.sqrt(128)))
                with torch.no_grad():
                    model.map_logit_scales.copy_(scales.log())
            probe = {}
            condition, stats = model._condition(*self.inputs, probe=probe)
            u = model._question_summary(*self.inputs[:2])
            for i, layer in enumerate(model.selection_layers):
                q = model.query_heads[i](u)
                k = model.key_heads[i](model.key_norms[i](self.features[layer]))
                for b, keys in enumerate(k.split([8, 16])):
                    if cosine:
                        scores = F.cosine_similarity(keys, q[b], dim=-1) * scales[i]
                    else:
                        scores = keys.mv(q[b]) / math.sqrt(128)
                    expected = scores.softmax(0).view(-1, 4).sum(-1)
                    torch.testing.assert_close(probe[f"map{layer}"][b], expected)
                if cosine:
                    for field in ("scale", "q_norm", "k_norm", "entropy_norm", "top_mass"):
                        stat = stats[f"map{layer}_{field}"]
                        self.assertTrue(torch.isfinite(stat) and not stat.requires_grad)
            if cosine:
                condition.square().sum().backward()
                for p in [model.map_logit_scales, *model.query_heads.parameters(),
                          *model.key_heads.parameters()]:
                    self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)
                self.assertTrue((model.map_logit_scales.grad != 0).all())
                with torch.no_grad():
                    for p in model.query_heads.parameters():
                        p.mul_(3)
                    for p in model.key_heads.parameters():
                        p.mul_(5)
                    scaled, _ = model._condition(*self.inputs)
                    torch.testing.assert_close(scaled, condition)

    def test_initialization_optimizer_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            rng = torch.random.get_rng_state()
            old = VisualSelectionPrefixModel(StubBase())
            torch.random.set_rng_state(rng)
            model = construct_with_v0_initialization_audit(StubBase(), 44, path, cosine_qk=True)
            for name, parameter in old.named_parameters():
                self.assertTrue(torch.equal(parameter, model.get_parameter(name)), name)
            self.assertEqual(sum(model._audit_parameters().values()), 1_864_966)
            trainer = V1Trainer.__new__(V1Trainer)
            trainer.model, trainer.optimizer = model, None
            trainer.head_learning_rates = None
            trainer.read_write_learning_rate, trainer.visual_av10_learning_rate = 3e-4, 1e-4
            optimizer = trainer.create_optimizer()
            groups = {g["group_name"]: g for g in optimizer.param_groups}
            self.assertEqual(groups["map_logit_scales"]["lr"], 1e-3)
            self.assertEqual(groups["maps"]["lr"], 1e-4)
            for name in ("value_projection", "prefix_output"):
                self.assertEqual(groups[name]["lr"], 3e-4)
            before = model.cosine_scales().detach()
            model(**_batch()).loss.backward()
            self.assertGreater(model.first_backward_gradients["map_logit_scales"], 0)
            optimizer.step()
            self.assertTrue((model.cosine_scales() != before).all())
            for source, other in ((model, old), (old, model)):
                source.save_v1(path)
                with self.assertRaisesRegex(ValueError, "architecture mismatch"):
                    other.load_v1(path)
                module = "slake.visual_selection_prefix_interface"
                with patch(module + ".AutoProcessor.from_pretrained"), patch(
                    module + ".AutoModelForImageTextToText.from_pretrained", return_value=StubBase()
                ):
                    loaded = VisualSelectionPrefixInterface(directory, "stub").model
                self.assertEqual(source.method_name, loaded.method_name)
                source._features = loaded._features = self.features
                torch.testing.assert_close(source._condition(*self.inputs)[0],
                                           loaded._condition(*self.inputs)[0], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
