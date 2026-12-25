import unittest
from pathvqa.cross_domain import normalize, score


class CrossDomainTest(unittest.TestCase):
    def test_format(self):
        self.assertEqual(normalize(" Left-Top. ", "endovis"), "left top")
        self.assertEqual(normalize("Tissue_Manipulation", "endovis"), "tissue manipulation")
        self.assertNotEqual(normalize("yes indeed", "gqa"), "yes")
        self.assertEqual(normalize("Blue-green", "gqa"), "blue-green")

    def test_group(self):
        records = [dict(question_id=str(i), answer=a, group=g, filename="x")
                   for i, (a, g) in enumerate([("kidney", "organ"), ("Idle", "state")])]
        preds = [dict(question_id=str(i), status="ok", answer="Kidney.") for i in range(2)]
        groups = score("endovis", records, preds)
        self.assertEqual(groups["overall"]["accuracy"], 50)
        self.assertEqual(groups["non_organ"]["accuracy"], 0)
        with self.assertRaises(ValueError):
            score("endovis", records, preds[::-1])
