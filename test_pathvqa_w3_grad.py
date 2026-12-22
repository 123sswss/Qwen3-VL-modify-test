import tempfile
import unittest
from pathlib import Path

import torch
from diagnostics.pathvqa_w3_grad import measure, groups, flat
from pathvqa.train_visual_selection_prefix import construct_with_v0_initialization_audit
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class GradientTest(unittest.TestCase):
    def test_native(self):
        with tempfile.TemporaryDirectory() as folder:
            model = construct_with_v0_initialization_audit(_Base(),44,Path(folder))
            model.install_wg("w3")
            model.eval()
            batch = _batch()
            def forward():
                return model(**batch).loss
            for i,scale in enumerate((0.,.5)):
                result,loss,error = measure(model,forward,scale)
                self.assertLess(error,1e-5)
                model.w3_eval_scale = scale
                model.zero_grad(set_to_none=True)
                forward().backward()
                for name, ps in groups(model).items():
                    torch.testing.assert_close(result[name][i], flat([p.grad for p in ps]),
                                               rtol=1e-4,atol=1e-7)
