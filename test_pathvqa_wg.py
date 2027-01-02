import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from diagnostics.pathvqa_w3 import grouped
from diagnostics.pathvqa_question_grad import MODULES, flat, split_grad
from pathvqa.train_visual_selection_prefix import V1Trainer, construct_with_v0_initialization_audit
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from slake.visual_selection_prefix import WG_TOTALS
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class WGTest(unittest.TestCase):
    def test_token_maps(self):
        from slake.visual_selection_prefix import VisualSelectionPrefixModel
        read = VisualSelectionPrefixModel._token_map
        torch.random.default_generator.manual_seed(44)
        q, k = torch.randn(3, 128), torch.randn(16, 128)
        pool = torch.tensor([0.1, -0.4, -torch.inf])
        scores = q[:2] @ k.T / 128**0.5
        with torch.autocast("cpu", dtype=torch.bfloat16):
            a1 = read(q, k, pool)
            a2 = read(q, k, pool, torch.tensor(1.))
        torch.testing.assert_close(a1, pool[:2].softmax(0) @ scores.softmax(1))
        torch.testing.assert_close(a2, (pool[:2]+scores.logsumexp(1)).softmax(0) @ scores.softmax(1))
        self.assertFalse(torch.allclose(a1, a2))
        for gamma in (None, torch.tensor(1.)):
            torch.testing.assert_close(read(q[:1].expand_as(q), k, pool, gamma), scores[0].softmax(0))

    @torch.inference_mode()
    def test_single17_equivalent_to_copying_final_map(self):
        from slake.visual_selection_prefix import VisualSelectionPrefixModel
        model = VisualSelectionPrefixModel(_Base(), init_seed=44).eval()
        model.install_wg("w3")
        model.install_token_reading("a1")
        batch = _batch()
        model.diagnostic_probe = {}
        model(**batch)
        maps = model.diagnostic_probe["map17"][0].repeat(3, 1)
        model.diagnostic_probe = {"override_merged_maps": maps}
        model(**batch)
        expected = model.diagnostic_probe["shift"]
        model.install_single17()
        model.diagnostic_probe = {}
        model(**batch)
        self.assertEqual(sum(model._audit_parameters().values()), 1_565_699)
        self.assertNotIn("map5", model.diagnostic_probe)
        self.assertNotIn("map11", model.diagnostic_probe)
        torch.testing.assert_close(model.diagnostic_probe["shift"], expected)

    def test_w3_ablations(self):
        from pathvqa.train_visual_selection_prefix import real_batch_preflight
        for mode in ("c_qmap", "c_gate", "c_image_only", "a1", "a2", "e", "d", "single17", "w3_single17", "fixed17"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                torch.random.default_generator.manual_seed(44)
                token_mode = mode in ("a1", "a2", "single17")
                spatial = mode in ("e", "d")
                visual = "split18" if token_mode or spatial or mode == "w3_single17" else mode
                model = construct_with_v0_initialization_audit(
                    _Base().bfloat16(), 44, Path(folder), visual_prompt_mode="c_gate" if mode == "fixed17" else visual)
                model.install_wg("w3")
                if token_mode:
                    model.install_token_reading("a1" if mode == "single17" else mode)
                if mode in ("single17", "w3_single17", "fixed17"):
                    model.install_single17()
                if mode == "fixed17":
                    # Recreate the same mock backbone embeddings and adapter RNG sequence.
                    torch.random.default_generator.manual_seed(44)
                    parent = construct_with_v0_initialization_audit(
                        _Base().bfloat16(), 44, Path(folder), visual_prompt_mode="split18")
                    parent.install_wg("w3")
                    parent.install_single17()
                    reference = dict(parent.named_parameters())
                    for key, p in model.named_parameters():
                        if p.requires_grad:
                            old_key = "layer_gate.bias" if key == "layer_gate.logits" else key
                            self.assertTrue(torch.equal(p, reference[old_key]), key)
                    self.assertEqual(sum(model._audit_parameters().values()), 1_565_315)
                if spatial:
                    model.install_spatial_reading(mode)
                batch = {k: torch.cat([v, v]) for k, v in _batch().items()}
                batch["question_source_ids"][1, 0] = 17
                batch["labels"][:, -2] = 14
                batch["pixel_values"] = batch["pixel_values"].bfloat16()
                def fake_logits(module, args, output):
                    output.logits = output.loss * torch.arange(32).expand(2, 25, 32)
                hook = model.base_model.register_forward_hook(fake_logits)
                real_batch_preflight(model, [0, 1], lambda _: batch, Path(folder), answer_90_10=True)
                hook.remove()
                trainer = V1Trainer.__new__(V1Trainer)
                trainer.model, trainer.optimizer = model, None
                trainer.head_learning_rates = None
                trainer.read_write_learning_rate, trainer.visual_av10_learning_rate = 3e-4, 1e-4
                opt = trainer.create_optimizer()
                model(**batch).loss.backward()
                opt.step()
                model.save_v1(folder)
                base = _Base().bfloat16()
                base.load_state_dict(model.base_model.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module+".AutoProcessor.from_pretrained"), patch(
                        module+".AutoModelForImageTextToText.from_pretrained", return_value=base):
                    restored = VisualSelectionPrefixInterface(folder, "stub").model
                self.assertEqual(restored.wg_variant, "w3")
                if mode == "fixed17":
                    self.assertEqual(restored.selection_layers, (17,))
                    self.assertEqual(len(restored.query_heads), 1)
                    self.assertEqual(len(restored.value_blocks), 3)
                    self.assertEqual(restored.ablation_mode, "c_gate")
                    self.assertTrue(torch.equal(restored.layer_gate.logits, model.layer_gate.logits))
                if mode == "w3_single17":
                    self.assertTrue(restored.single17)
                    self.assertFalse(hasattr(restored, "token_reading"))
                if token_mode:
                    self.assertEqual(restored.token_reading, "a1" if mode == "single17" else mode)
                    self.assertEqual(getattr(restored, "single17", False), mode == "single17")
                if spatial:
                    self.assertEqual(restored.spatial_reading, mode)
                for m in (model.eval(), restored):
                    m.diagnostic_probe = {}
                    m(**batch)
                shift = model.diagnostic_probe["shift"]
                self.assertEqual(shift.shape, (2, 20, 2560))
                self.assertTrue(torch.equal(shift, restored.diagnostic_probe["shift"]))
                if mode == "e":
                    for layer in (5, 11, 17):
                        maps = restored.diagnostic_probe[f"reference_map{layer}"]
                        torch.testing.assert_close(maps[0], maps[1])
                        torch.testing.assert_close(maps[0].sum(), torch.tensor(1.))

    def test_variants(self):
        for v,total in WG_TOTALS.items():
            with self.subTest(v=v), tempfile.TemporaryDirectory() as folder:
                torch.random.default_generator.manual_seed(44)
                model = construct_with_v0_initialization_audit(_Base(),44,Path(folder))
                batch = _batch()
                model.diagnostic_probe = {}
                def loss():
                    return model(**batch).loss
                _,paths,_ = split_grad(model,loss)
                q_grad = torch.autograd.grad(loss(),model.query_heads[0].weight)[0]
                old = model.diagnostic_probe["shift"]
                gate_grad = torch.autograd.grad(loss(),model.layer_gate.weight)[0]
                model.first_backward_gradients.clear()
                rng = torch.random.get_rng_state()
                model.install_wg(v)
                self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
                self.assertEqual(sum(model._audit_parameters().values()),total)
                trainer = V1Trainer.__new__(V1Trainer)
                trainer.model,trainer.optimizer = model,None
                trainer.head_learning_rates = None
                trainer.read_write_learning_rate,trainer.visual_av10_learning_rate = 3e-4,1e-4
                opt = trainer.create_optimizer()
                loss().backward()
                shift = model.diagnostic_probe["shift"]
                if v=="w3f":
                    c = model.diagnostic_probe["condition"].detach().requires_grad_()
                    shared = model.prefix_output(c.relu())
                    actual = model._prefix_shift(c)
                    torch.testing.assert_close(shift, grouped(model.prefix_output,c.relu(),old,.5))
                    self.assertTrue(torch.equal(actual,shift))
                    upstream = torch.randn_like(actual)
                    targets = [c, *model.prefix_output.parameters()]
                    got = torch.autograd.grad(actual, targets, upstream)
                    expected = torch.autograd.grad(shared, targets, upstream.sum(1))
                    for a,b in zip(got,expected):
                        torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-5)
                elif v=="w3":
                    x = model.diagnostic_probe["condition"].relu()
                    torch.testing.assert_close(shift,grouped(model.prefix_output,x,old,.5))
                    torch.testing.assert_close(shift.mean(1),old)
                    self.assertGreater(model.debug_context["w3_rank"],1.)
                    model.eval()
                    for scale in (.5, 0., .25, .75, 1.):
                        model.w3_eval_scale = scale
                        actual = model._prefix_shift(x)
                        torch.testing.assert_close(actual, grouped(model.prefix_output,x,old,scale))
                        torch.testing.assert_close(actual.mean(1), old)
                        if scale == .5:
                            self.assertTrue(torch.equal(actual, shift))
                    model.train()
                    self.assertTrue(torch.equal(model._prefix_shift(x), shift))
                else:
                    self.assertTrue(torch.equal(old,shift))
                    torch.testing.assert_close(gate_grad,model.layer_gate.weight.grad)
                if v=="g1":
                    actual = flat([p.grad for name in MODULES for p in getattr(model,name).parameters()])
                    expected = .25*paths[0]+paths[1:].sum(0)
                    self.assertLess(float((actual-expected).norm()/expected.norm()),1e-5)
                    torch.testing.assert_close(q_grad,model.query_heads[0].weight.grad)
                if v=="g2":
                    self.assertIsNot(model.gate_pool.weight,model.question_pool.weight)
                    self.assertGreater(model.first_backward_gradients["gate_pool.weight"],0)
                    self.assertGreater(model.first_backward_gradients["question_pool.weight"],0)
                for name,p in model.named_parameters():
                    if p.requires_grad:
                        self.assertTrue(torch.isfinite(p.grad).all(),name)
                opt.step()
                if v=="g2":
                    self.assertFalse(torch.equal(model.gate_pool.weight,model.question_pool.weight))
                model.save_v1(folder)
                base = _Base()
                base.load_state_dict(model.base_model.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module+".AutoProcessor.from_pretrained"), patch(
                        module+".AutoModelForImageTextToText.from_pretrained",return_value=base):
                    restored = VisualSelectionPrefixInterface(folder,"stub").model
                restored.diagnostic_probe = {}
                with torch.no_grad():
                    loss()
                    restored(**batch)
                self.assertTrue(torch.equal(model.diagnostic_probe["shift"],restored.diagnostic_probe["shift"]))
