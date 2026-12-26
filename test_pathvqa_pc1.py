import unittest
from types import SimpleNamespace

import torch
from diagnostics.pathvqa_pc1 import fit, project, report, evaluate


class PC1Test(unittest.TestCase):
    def test_projection(self):
        x = torch.tensor([[1.,1.],[1.,3.],[9.,1.],[9.,3.]])
        mu, v, ratio = fit(x)
        self.assertAlmostEqual(ratio, 16/17)
        torch.testing.assert_close(project(x, mu, v, "pc1"), torch.tensor([[1.,2.],[1.,2.],[9.,2.],[9.,2.]]))
        torch.testing.assert_close(project(x, mu, v, "residual")+project(x, mu, v, "pc1"), x+mu)

    def test_interventions(self):
        x = torch.tensor([[2., 4.]])
        class Dummy(torch.nn.Module):
            def _question_summary(self, question, valid):
                return x
        model = Dummy()
        seen = []
        def infer(image, prompt, *, question, **kwargs):
            self.assertEqual((prompt, question), ("why?", "why?"))
            seen.append(model._question_summary(None,None).tolist()[0])
            return "yes" if len(seen)<3 else "no"
        api = SimpleNamespace(model=model, infer=infer)
        row = evaluate(api, None, dict(question="why?", prediction="yes", reference="yes",
                       question_id="1", image_id="i", question_type="yes/no", answer_type="yes/no"),
                       torch.tensor([1., 1.]), torch.tensor([1.,0.]))
        self.assertEqual(seen, [[2.,4.],[2.,1.],[1.,4.],[1.,1.]])
        self.assertEqual(report([row])["mean"]["losses"], 1)
        self.assertNotIn("_question_summary", vars(model))
