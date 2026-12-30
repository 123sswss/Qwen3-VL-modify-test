"""CPU contracts for W3 question, text and visual sensitivity sweeps."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from pathvqa.answer_supervision import answer_forward
from pathvqa.train_visual_selection_prefix import (
    AnswerTrainer, construct_with_v0_initialization_audit, parse_training_args,
)
from slake.visual_selection_prefix import CONFIG_NAME
from slake.visual_selection_offset import _Visual18Block
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from test_visual_selection_prefix_direct import _batch
from test_w3_read_layouts import backbone


CASES = (
    ("h4_64", 64, [6, 8, 6], 1663555),
    ("h4_256", 256, [6, 8, 6], 2292355),
    ("h2_p10", 128, [3, 4, 3], 1839363),
    ("h2_p30", 128, [9, 12, 9], 1890563),
    ("h2_p40", 128, [12, 16, 12], 1916163),
    ("h2_p50", 128, [15, 20, 15], 1941763),
    ("h3_v9", 128, [6, 8, 6], 1855747),
    ("h3_v36", 128, [6, 8, 6], 1883395),
)


class ScreenTest(unittest.TestCase):
    def test_screen_and_reload(self):
        previous = None
        for screen, width, sizes, total in CASES:
            with self.subTest(screen=screen), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(44)
                base = backbone()
                n = sum(sizes)

                # The original CPU stub has a hard-coded image position at 20.
                def forward(input_ids, attention_mask, pixel_values, image_grid_thw, labels=None):
                    inputs = base.embedding(input_ids).clone()
                    inputs[:, n:n+2] = base.model.visual(pixel_values, image_grid_thw)
                    return base.model.language_model(inputs_embeds=inputs)

                base.forward = forward
                model = construct_with_v0_initialization_audit(base, 44, Path(folder))
                model.install_wg("w3")
                old = dict(model.named_parameters())
                state = torch.get_rng_state()
                model.install_w3_screen(screen)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                self.assertEqual(sum(model._audit_parameters().values()), total)
                self.assertEqual(model.layer_gate.in_features, width)
                self.assertEqual(model.query_heads[0].in_features, width)
                self.assertEqual(model.query_heads[0].out_features, 128)
                visual = {"h3_v9": [4, 5], "h3_v36": [16, 20]}.get(screen)
                for name, param in model.named_parameters():
                    if visual:
                        if name not in ("visual_s8", "visual_av10"):
                            self.assertIs(param, old[name])
                    elif name != "p20" and (n != 20 or name.startswith((
                        "key_heads.", "prefix_output.", "value_blocks.", "visual_",
                    ))):
                        self.assertIs(param, old[name])
                for x, y in zip(old["p20"].split([6, 8, 6]), model.p20.split(sizes)):
                    common = min(len(x), len(y))
                    self.assertTrue(torch.equal(x[:common], y[:common]))
                if n >= 30:
                    parts = model.p20.detach().split(sizes)
                    if previous is not None:
                        for before, after in zip(previous, parts):
                            self.assertTrue(torch.equal(before, after[:len(before)]))
                    previous = parts
                    embed = model.get_input_embeddings().weight.detach()
                    rows = torch.randint(len(embed), (n,), generator=torch.Generator().manual_seed(44))
                    appended = torch.cat([part[-k:] for part, k in zip(parts, (3, 4, 3))])
                    self.assertTrue(torch.equal(appended, embed[rows[-10:]]))
                batch = _batch()
                if visual:
                    blocks = base.model.visual.blocks
                    self.assertEqual([i for i, b in enumerate(blocks)
                                      if isinstance(b, _Visual18Block)], [17])
                    for key, length in zip(("visual_s8", "visual_av10"), visual):
                        param = getattr(model, key)
                        common = min(len(old[key]), length)
                        self.assertEqual(tuple(param.shape), (length, 1024))
                        self.assertTrue(torch.equal(param[:common], old[key][:common]))
                    captured = []
                    def capture(module, args, kwargs):
                        captured.append((args[0].detach(), kwargs["cu_seqlens"].tolist(),
                                         kwargs["position_embeddings"][0].shape[0]))
                    handle = blocks[17].block.register_forward_pre_hook(capture, with_kwargs=True)
                expanded, _, _ = model._expand(batch)
                self.assertTrue(expanded["labels"][:, :n].eq(-100).all())
                for field in ("input_ids", "attention_mask", "labels"):
                    self.assertTrue(torch.equal(expanded[field][:, n:], batch[field]))
                x = torch.randn(2, 192)
                shift = model._prefix_shift(x)
                self.assertEqual(shift.shape, (2, n, 2560))
                torch.testing.assert_close(shift.mean(1), model.prefix_output(x.relu()))
                for group in shift.split(sizes, dim=1):
                    self.assertTrue(torch.equal(group, group[:, :1].expand_as(group)))
                model(**batch).loss.backward()
                if visual:
                    handle.remove()
                    (tokens, cu, rotary_len), = captured
                    length = sum(visual)
                    self.assertEqual(cu, [0, 8 + length])
                    self.assertEqual(rotary_len, 8 + length)
                    self.assertTrue(torch.equal(tokens[:length], torch.cat((model.visual_s8, model.visual_av10))))
                    for key in ("visual_s8", "visual_av10"):
                        self.assertGreater(model.first_backward_gradients[key], 0)
                self.assertEqual(model.last_injection_audit["positions"], n)
                for key in ("p20", "text_projection.weight", "layer_gate.weight",
                            "query_heads.0.weight", "prefix_output.weight"):
                    self.assertGreater(model.first_backward_gradients[key], 0)
                trainer = object.__new__(AnswerTrainer)
                trainer.optimizer, trainer.model = None, model
                trainer.read_write_learning_rate = 3e-4
                trainer.visual_av10_learning_rate = 1e-4
                trainer.head_learning_rates = None
                groups = {g["group_name"]: g for g in trainer.create_optimizer().param_groups}
                for key, rate in (("visual_s8", 3e-5), ("visual_av10", 1e-4)):
                    self.assertEqual(groups[key]["lr"], rate)
                    self.assertIs(groups[key]["params"][0], getattr(model, key))
                self.assertIs(groups["p20"]["params"][0], model.p20)
                self.assertEqual([groups[g]["lr"] for g in ("value_projection", "prefix_output")],
                                 [3e-4, 3e-4])
                model.save_v1(folder)
                cfg = json.loads((Path(folder) / CONFIG_NAME).read_text(encoding="utf8"))
                self.assertEqual(cfg["visual_tokens"], visual or [8, 10])
                if visual:
                    self.assertEqual(cfg["visual_prompt_layers"], [17])
                self.assertEqual(cfg["wg_config"], {"groups": sizes, "scale": 0.5})
                fresh = backbone()
                fresh.load_state_dict(base.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module+".AutoProcessor.from_pretrained"), patch(
                        module+".AutoModelForImageTextToText.from_pretrained", return_value=fresh):
                    interface = VisualSelectionPrefixInterface(folder, "stub")
                self.assertEqual(interface.prefix_tokens, n)
                self.assertEqual(interface.model.question_width, width)
                for key, value in interface.model.named_parameters():
                    if value.requires_grad:
                        self.assertTrue(torch.equal(value, dict(model.named_parameters())[key]))
                torch.testing.assert_close(interface.model._prefix_shift(x), shift)
                if visual:
                    torch.testing.assert_close(interface.model(**batch).loss, model.eval()(**batch).loss)
                    cfg["visual_tokens"] = [8, 10]
                    (Path(folder) / CONFIG_NAME).write_text(json.dumps(cfg), encoding="utf8")
                    with self.assertRaisesRegex(ValueError, "H3 visual"):
                        model.load_v1(folder)

    def test_supervision_positions(self):
        for n in (10, 20, 30, 40, 50):
            logits = torch.zeros(1, n+4, 5, requires_grad=True)
            def model(**inputs):
                return SimpleNamespace(logits=logits)
            model.prefix_tokens = n
            loss = answer_forward(model, {"labels": torch.tensor([[-100, 2, 4, -100]])})[0]
            loss.backward()
            expected = torch.zeros_like(logits)
            expected[0, n] = 0.9 / 5
            expected[0, n, 2] -= 0.9
            expected[0, n+1] = 0.1 / 5
            expected[0, n+1, 4] -= 0.1
            torch.testing.assert_close(logits.grad, expected)

    def test_queue(self):
        self.check_queue("h4_h2", CASES[:4])

    def test_long_queue(self):
        self.check_queue("h2_long", CASES[4:6])

    def test_h3_queue(self):
        self.check_queue("h3", CASES[6:])

    def check_queue(self, mode, cases):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        with tempfile.TemporaryDirectory() as folder:
            shutil.copyfile(Path(__file__).with_name("run_w3_controls.sh"), Path(folder)/"queue.sh")
            cmd = ('flock() { return 0; }; git() { echo test; }; '
                   'stub() { if [[ $1 == -m ]]; then echo "$*" >> calls; fi; }; source queue.sh ' + mode)
            proc = subprocess.run([bash, "-c", cmd], cwd=folder, capture_output=True,
                                  env=dict(os.environ, V1_PYTHON="stub"))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            calls = (Path(folder)/"calls").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(calls), 2 * len(cases))
            for i, (screen, *_) in enumerate(cases):
                cmd = calls[2*i].split()[2:]
                args, _, _, save = parse_training_args(cmd)
                self.assertEqual((args.w3_screen, args.model_seed, save), (screen, 44, (3,4,5)))
                self.assertEqual((args.wg_variant, args.read_write_learning_rate), ("w3", 3e-4))
                self.assertTrue(args.correct_loss_accumulation and args.answer_90_10)
                for flag in ("--no-instruction", "--split validation", "--temperature 0",
                             "--max-new-tokens 32", "--answer-mode raw",
                             f"pathvqa_{screen}_seed44/checkpoints/epoch_5 "):
                    self.assertIn(flag, calls[2*i+1])
            with self.assertRaises(SystemExit):
                parse_training_args(cmd + ["--w3-block-width", "32"])
