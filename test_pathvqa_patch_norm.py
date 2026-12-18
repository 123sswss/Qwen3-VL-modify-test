import json
import unittest

import torch

from diagnostics.pathvqa_patch_norm import analyze_layer, aggregate, spectrum


class PatchNormTest(unittest.TestCase):
    def test_spike(self):
        g = torch.Generator().manual_seed(7)
        x = torch.randn(200,32,generator=g,dtype=torch.float64)
        x[0,4] += 3000
        p = torch.rand(2,200,generator=g).softmax(1)
        data, details = analyze_layer(x,p,torch.tensor([1,0]))
        raw = data["raw"]["geometry"]
        self.assertLess(raw["participation_rank"],1.01)
        self.assertGreater(raw["top_norm_pc1_share"],.99)
        self.assertGreater(raw["rank_drop_top1pct"],20)
        self.assertGreater(raw["rank_drop_peak_channel"],20)
        self.assertEqual(details["high_variance_channels"][0],4)
        self.assertEqual(details["peak_pc1_index"],0)
        for name in ("layernorm","rmsnorm","l2","remove_pc1"):
            self.assertGreater(data[name]["geometry"]["participation_rank"],20)
        self.assertAlmostEqual(data["l2"]["geometry"]["participation_rank"],
                               data["rmsnorm"]["geometry"]["participation_rank"],places=4)
        group = dict(layers={"11":data},details={"11":details})
        report = aggregate([group,group])
        self.assertAlmostEqual(report["11"]["raw"]["cross_image_abs_pc1_cos_median"],1)
        json.dumps(report,allow_nan=False)

    def test_shared_axis(self):
        v = torch.randn(48,64,generator=torch.Generator().manual_seed(11),dtype=torch.float64)
        v[::2] += 50
        spec, pc = spectrum(v,True)
        self.assertGreater(spec["pc1_cumulative"],.99)
        self.assertGreater(float(pc.sum().abs()/8),.99)
        data,_ = analyze_layer(v,torch.eye(48)[:2],torch.tensor([1,0]))
        raw = data["raw"]["geometry"]
        self.assertLess(raw["rank_drop_top1pct"],1.01)
        self.assertLess(raw["max_channel_share"],.02)
        self.assertGreater(data["layernorm"]["geometry"]["participation_rank"],15)
