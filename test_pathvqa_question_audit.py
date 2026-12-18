import json
import unittest
from types import SimpleNamespace

import torch

from diagnostics.pathvqa_question_audit import inspect, report, sample
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class QuestionTest(unittest.TestCase):
    def test_screen(self):
        torch.random.default_generator.manual_seed(42)
        model = VisualSelectionPrefixModel(_Base()).eval()
        batch = _batch()
        seen = []

        def infer(*args, question, **kwargs):
            seen.append(question)
            batch["question_source_ids"][0,0] = 12 if question == "A" else 14
            model(**batch)
            return "yes"

        entries = [dict(question=q, question_id=q, image_id="im", reference="yes",
                        prediction="yes", question_type="yes/no") for q in "AB"]
        rows = inspect(SimpleNamespace(model=model, infer=infer), None, entries, [(0,1),(1,0)])
        self.assertEqual("".join(seen), "ABAAABBB")
        self.assertIsNone(model.diagnostic_probe)
        self.assertFalse(model.layer_gate._forward_hooks)
        self.assertGreater(rows[0]["stats"]["gate_tv"], 0)
        self.assertGreater(rows[0]["stats"]["patch5_tv"], 0)
        rows[0]["query"]["correct"] = False
        stats = report(rows)
        self.assertEqual(stats["query"]["ci95"], [-50,-50])
        json.dumps([rows,stats], allow_nan=False)

    def test_sample(self):
        items = [dict(image_id=str(i), question=q) for i in range(832) for q in ("a","A","b")]
        pairs = sample(items)
        self.assertEqual(pairs, sample(items))
        self.assertEqual(len(pairs), 96)
        for batch in pairs.values():
            for i,j in batch:
                self.assertEqual(i//3,j//3)
                self.assertNotEqual(items[i]["question"].lower(), items[j]["question"].lower())
