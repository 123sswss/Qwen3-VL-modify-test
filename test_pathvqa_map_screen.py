import unittest
from types import SimpleNamespace
import torch

from diagnostics.pathvqa_map_screen import inspect, interventions, report, run, MODES
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class MapScreenTest(unittest.TestCase):
    def test_transformations(self):
        maps = torch.arange(48.).reshape(3,16).softmax(1)
        maps = torch.stack([m.roll(i) for i,m in enumerate(maps)])
        donor = maps.flip(1)
        v = interventions(maps, donor, "test")
        self.assertEqual(tuple(v), MODES[1:])
        torch.testing.assert_close(v["cycle"], maps.roll(-1, 0))
        torch.testing.assert_close(v["only17"], maps[2].repeat(3,1))
        torch.testing.assert_close(v["mean"], maps.mean(0).repeat(3,1))
        torch.testing.assert_close(v["shuffle"] @ v["shuffle"].T, maps @ maps.T)
        torch.testing.assert_close(v["shuffle"].sort().values, maps.sort().values)
        self.assertFalse(torch.equal(v["shuffle"], maps))
        torch.testing.assert_close(v["donor"], donor)

    def test_paired_prefill(self):
        torch.random.default_generator.manual_seed(44)
        batch = _batch()
        entries = [dict(image_id="abc", question_id=i, question=q, reference="yes",
                        question_type="yes/no", answer_type="yes/no", prediction="yes")
                   for i,q in enumerate(("target?", "donor?"))]
        for name in ("w3","a1"):
            model = VisualSelectionPrefixModel(_Base(), init_seed=44)
            model.install_wg("w3")
            if name == "a1":
                model.install_token_reading(name)
            model.eval()

            def infer(image, prompt, *, question, temperature, max_new_tokens):
                self.assertEqual((prompt, temperature, max_new_tokens), (question,0,32))
                batch["question_source_ids"][0,0] = 13 if question == "target?" else 27
                model(**batch)
                return "yes"

            api = SimpleNamespace(model=model, infer=infer)
            normal = run(api,None,entries[0])
            v = interventions(normal["maps"], normal["maps"], "abc")
            for mode in ("cycle","only17","mean"):
                result = run(api,None,entries[0],v[mode])
                z = normal["z"]
                expected = {"cycle":z.roll(-1,0), "only17":z[-1:].expand_as(z),
                            "mean":z.mean(0).expand_as(z)}[mode]
                torch.testing.assert_close(result["z"], expected, atol=1e-5, rtol=1e-4)
            rows = inspect(api,None,entries,[(0,1),(1,0)])
            self.assertIsNone(model.diagnostic_probe)
            self.assertEqual(report(rows)["donor"]["accuracy"],100.)
            rows[0]["cycle"].update(prediction="no",correct=False)
            self.assertEqual(report(rows)["cycle"]["delta_pp"],-50.)
