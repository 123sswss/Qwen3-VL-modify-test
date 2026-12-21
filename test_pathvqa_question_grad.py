import unittest
import torch
from diagnostics.pathvqa_question_grad import MODULES, flat, split_grad, parameter_stats
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class GradTest(unittest.TestCase):
    def test_paths(self):
        for v in ("v1","e0b","e4b"):
            torch.random.default_generator.manual_seed(44)
            model = VisualSelectionPrefixModel(_Base()).eval()
            if v=="e0b":
                from slake.visual_selection_write_heads import install_head
                install_head(model,"d2")
            elif v=="e4b":
                model.install_value_variant(v)
            batch = _batch()
            loss = lambda:model(**batch).loss
            ref = flat(torch.autograd.grad(loss(),[p for n in MODULES for p in getattr(model,n).parameters()]))
            u,x,s = split_grad(model,loss)
            self.assertLess(float((x.sum(0)-ref).norm()/ref.norm()),1e-4)
            self.assertEqual(tuple(u.shape),(4,128))
            self.assertIsNotNone(parameter_stats(model,x)["encoder"]["ratio"])
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            self.assertFalse(model.layer_gate._forward_pre_hooks)
