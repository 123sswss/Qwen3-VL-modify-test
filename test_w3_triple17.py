import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
from pathvqa.train_visual_selection_prefix import parse_training_args
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class Triple17Test(unittest.TestCase):
    def test_readers(self):
        args, *_ = parse_training_args((
            "--wg-variant w3 --triple17 --answer-90-10 --correct-loss-accumulation "
            "--read-write-learning-rate 3e-4 --epochs 5 --save-epochs 3 4 5 "
            "--experiment-name stub --output-dir stub").split())
        self.assertTrue(args.triple17)
        torch.manual_seed(44)
        model = VisualSelectionPrefixModel(_Base())
        model.install_wg("w3")
        original = dict(model.named_parameters())
        model.install_triple17()
        self.assertEqual(model.selection_layers, (17, 17, 17))
        self.assertEqual(sum(model._audit_parameters().values()), 1864963)
        self.assertEqual(original.keys(), dict(model.named_parameters()).keys())
        for name, p in model.named_parameters():
            self.assertIs(p, original[name])
        model.diagnostic_capture_features = True
        model.diagnostic_probe = {}
        batch = _batch()
        keys_in = []
        for head in model.key_norms:
            head.register_forward_pre_hook(lambda m, a: keys_in.append(a[0].detach()))
        model(**batch).loss.backward()
        probe = model.diagnostic_probe
        self.assertEqual(set(probe["features"]), {17, "value"})
        self.assertEqual(len(keys_in), 3)
        for i, h in enumerate(keys_in):
            torch.testing.assert_close(h, probe["features"][17])
            self.assertIn(f"map17_head{i}", probe)
            for heads in (model.query_heads, model.key_heads, model.value_blocks):
                self.assertGreater(heads[i].weight.grad.norm().item(), 0)
        self.assertGreater(model.layer_gate.weight.grad.norm().item(), 0)
        self.assertGreater(model.visual_s8.grad.norm().item(), 0)
        self.assertGreater(model.visual_av10.grad.norm().item(), 0)
        with tempfile.TemporaryDirectory() as folder:
            model.save_v1(folder)
            base = _Base()
            base.load_state_dict(model.base_model.state_dict())
            module = "slake.visual_selection_prefix_interface"
            with patch(module+".AutoProcessor.from_pretrained"), patch(
                    module+".AutoModelForImageTextToText.from_pretrained", return_value=base):
                restored = VisualSelectionPrefixInterface(folder, "stub").model
            self.assertEqual(restored.selection_layers, (17, 17, 17))
            torch.testing.assert_close(restored(**batch).loss, model.eval()(**batch).loss)

    def test_chain(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        for case in ("success", "failed46", "stop"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                name = "w3_controls_20261227_194118_538745"
                root = Path(folder) / "pathvqa/outputs/阶段一/WG"
                prev = root / name
                prev.mkdir(parents=True)
                (root / ".run.lock").touch()
                (prev / "config.txt").touch()
                (prev / "SKIP_2").touch()
                for d in [prev] + [prev / f"pathvqa_c_no_visual_seed{s}" for s in (44,45,46)]:
                    d.mkdir(exist_ok=True)
                    (d / "exit_status.txt").write_bytes(b"stage=completed\nexit_code=0\n")
                ev = d / "eval_validation_no_instruction/epoch_5"
                ev.mkdir(parents=True)
                (ev / "pathvqa_summary.json").write_bytes(b"{}")
                if case == "failed46":
                    (d / "exit_status.txt").write_bytes(b"stage=train\nexit_code=1\n")
                if case == "stop":
                    (prev / "STOP").touch()
                shutil.copyfile(Path(__file__).with_name("run_w3_triple17.sh"), Path(folder)/"queue.sh")
                cmd = ('flock() { echo "$*" > locked; }; git() { echo test; }; '
                       'stub() { echo "$*" >> calls; }; source queue.sh ' + name)
                proc = subprocess.run([bash, "-c", cmd], cwd=folder, capture_output=True,
                                      env=dict(os.environ, V1_PYTHON="stub"))
                self.assertEqual((Path(folder)/"locked").read_text().strip(), "9")
                calls = Path(folder)/"calls"
                self.assertEqual(proc.returncode == 0, case == "success", proc.stderr)
                self.assertEqual(calls.exists(), case == "success")
                if calls.exists():
                    lines = calls.read_text(encoding="utf-8").splitlines()
                    self.assertIn("--triple17", lines[0])
                    self.assertIn("--no-instruction", lines[1])
                    self.assertIn("--split validation", lines[1])
