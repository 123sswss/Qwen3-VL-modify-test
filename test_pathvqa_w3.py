import unittest
import json
from types import SimpleNamespace
import torch
from diagnostics.pathvqa_w3 import evaluate, summarize, grouped
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class W3Test(unittest.TestCase):
    @torch.inference_mode()
    def test_w3(self):
        torch.random.default_generator.manual_seed(42)
        model = VisualSelectionPrefixModel(_Base()).eval()
        x = torch.rand(1,192)
        layer = model.prefix_output
        base = layer(x)
        shift = grouped(layer,x,base,.5)
        torch.testing.assert_close(shift.mean(1),base)
        torch.testing.assert_close(shift[:,0],shift[:,5])
        torch.testing.assert_close(shift[:,6],shift[:,13])
        torch.testing.assert_close(shift[:,14],shift[:,19])
        torch.testing.assert_close(shift[:,0]-shift[:,6],.5*(x[:,:64]@layer.weight[:,:64].T-
                                                            x[:,64:128]@layer.weight[:,64:128].T))
        batch = _batch()
        def infer(*args, question, **kwargs):
            batch["question_source_ids"][0,0] = 12 if question=="A" else 14
            model(**batch)
            return "yes"
        entries = [dict(question=q,question_id=q,image_id="i",reference="yes",
                        prediction="yes",question_type="yes/no") for q in "AB"]
        interface = SimpleNamespace(model=model,infer=infer)
        for pairs in ([(0,1),(1,0)],None):
            group = evaluate(interface,None,entries,[0,1],pairs)
            result = summarize([group],bool(pairs))
            self.assertAlmostEqual(result["scales"]["0.0"]["geometry"]["rank"],1)
            self.assertGreater(result["scales"]["1.0"]["geometry"]["rank"],1)
            json.dumps(result,allow_nan=False)
            self.assertFalse(layer._forward_hooks)
