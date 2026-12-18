import unittest
from types import SimpleNamespace

import torch

from diagnostics.pathvqa_value_audit import inspect_one, intervention, pairs, summarize
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from slake.visual_selection_write_heads import install_head
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class ValueAuditTest(unittest.TestCase):
    @torch.inference_mode()
    def test_all_heads(self):
        torch.random.default_generator.manual_seed(44)
        for name in ("v1", "c1", "d1", "d2"):
            model = VisualSelectionPrefixModel(_Base(), cosine_qk=name == "c1").eval()
            if name.startswith("d"):
                install_head(model, name)
            batch = _batch()
            expected = model(**batch).loss.clone()
            seen = []

            def infer(*args, **kwargs):
                handle = model.value_norms[0].register_forward_pre_hook(
                    lambda m, inputs: seen.append(inputs[0].clone()))
                loss = model(**batch).loss
                handle.remove()
                if len(seen) == 1:
                    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
                return " Yes "

            meta = dict(question_id="1", image_id="i", question="one?", reference="yes",
                        prediction="yes", question_type="yes/no")
            item = inspect_one(SimpleNamespace(model=model, infer=infer), None, meta)
            original, global_mean, local, double = seen
            torch.testing.assert_close(local, original - global_mean)
            torch.testing.assert_close(double, original + local)
            self.assertIsNone(model.diagnostic_probe)
            self.assertFalse(model.value_norms[0]._forward_pre_hooks)
            self.assertEqual(pairs([item, item]), [])
            other = (dict(item[0], question="two?", question_id="2"), *item[1:])
            report = summarize([dict(rows=[item[0], other[0]], pairs=pairs([item, other]))])
            self.assertEqual(report["pairs"], 1)
            self.assertEqual(report["overall"]["accuracy"]["normal"], 100)
            with self.assertRaisesRegex(RuntimeError, "cancel"):
                with intervention(model, "normal"):
                    raise RuntimeError("cancel")
            self.assertIsNone(model.diagnostic_probe)
            self.assertFalse(model.value_norms[0]._forward_pre_hooks)
