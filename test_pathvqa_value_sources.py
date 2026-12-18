import json
import unittest
from types import SimpleNamespace

import torch
from diagnostics.pathvqa_question_audit import run
from diagnostics.pathvqa_value_sources import LAYERS, capture, measure, summarize
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from test_visual_selection_offset import _Base, _Merger
from test_visual_selection_prefix_direct import _batch


class SourceTest(unittest.TestCase):
    def test_metrics(self):
        v = torch.eye(4)
        p = v[:2]
        donor = torch.tensor([1,0])
        geom, stats, delta = measure(v,p,donor)
        self.assertAlmostEqual(geom["participation_rank"],3)
        self.assertEqual(geom["mean_pair_cos"],0)
        torch.testing.assert_close(stats["gain"],torch.ones(2))
        torch.testing.assert_close(delta,measure(v+10,p,donor)[2])

    @torch.inference_mode()
    def test_replay(self):
        torch.random.default_generator.manual_seed(42)
        model = VisualSelectionPrefixModel(_Base()).eval()
        vis = model.base_model.model.visual
        vis.deepstack_visual_indexes = LAYERS
        vis.deepstack_merger_list = torch.nn.ModuleList(_Merger().bfloat16() for _ in LAYERS)
        vis.merger.bfloat16()
        for l, merger in zip(LAYERS,vis.deepstack_merger_list):
            def read_layer(m, args, y, merger=merger):
                merger(y)
            vis.blocks[l].register_forward_hook(read_layer)
        batch = _batch()
        batch["pixel_values"] = batch["pixel_values"].bfloat16()

        def prepare(*args,question):
            batch["question_source_ids"][0,0] = 12 if question=="A" else 14
            return batch

        def infer(*args,question,**kwargs):
            model(**prepare(question=question))
            return "yes"

        interface = SimpleNamespace(model=model,device="cpu",infer=infer,prepare_inputs=prepare)
        rows = []
        for q,d in [("A","B"),("B","A")]:
            state = run(interface,None,dict(question=q,reference="yes"),"normal")
            rows.append(dict(question_id=q,question=q,donor_id=d,grid=state["grid"],
                             maps={k:v.tolist() for k,v in state.items() if k.startswith(("map","patch"))}))
        result = capture(interface,None,rows)
        self.assertEqual(model.base_model.model.language_model.calls,2)
        self.assertFalse(model._active)
        json.dumps(summarize([result]),allow_nan=False)
        for sources in result["layers"].values():
            self.assertEqual(len(sources),4)
            self.assertLess(sources["centered_patch"]["geometry"]["delta_error"],1e-4)
        rows[0]["maps"]["map5"][0] += 0.2
        with self.assertRaises(AssertionError):
            capture(interface,None,rows)
        self.assertFalse(model._active)
        self.assertFalse(vis.deepstack_merger_list[0]._forward_hooks)
