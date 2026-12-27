"""CPU-only contracts for W3 Visual18 depth and removal."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
from pathvqa.train_visual_selection_prefix import V1Trainer, parse_training_args
from slake.visual_selection_prefix import VisualSelectionPrefixModel
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from test_pathvqa_read import build
from test_visual_selection_offset import _Base
from test_visual_selection_prefix_direct import _batch


class Visual6Test(unittest.TestCase):
    def test_queue(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        for action, expected in (("all", 6), ("skip", 4), ("interrupt", 4), ("fail", 0)):
            with self.subTest(action=action), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                shutil.copyfile(Path(__file__).with_name("run_w3_controls.sh"), root / "queue.sh")
                stub = root / "fake"
                stub.write_text("""#!/usr/bin/env bash
set -eu
case "$2" in
  pathvqa.train_visual_selection_prefix)
    [[ "$ACTION" != fail ]] || exit 17
    if [[ "$ACTION" == interrupt && "$*" == *v18_private_seed45* ]]; then
      for d in pathvqa/outputs/阶段一/WG/w3_controls_*; do touch "$d/SKIP_2"; done
      echo '[W3_SKIP_2]'
      exit 42
    fi ;;
  pathvqa.pathvqa_official_eval)
    if [[ "$ACTION" == skip && "$*" == *v18_private_seed44* ]]; then
      for d in pathvqa/outputs/阶段一/WG/w3_controls_*; do touch "$d/SKIP_2"; done
    fi ;;
esac
""", encoding="utf-8", newline="\n")
                stub.chmod(0o755)
                command = 'flock() { return 0; }; git() { echo local_test; }; source queue.sh visual6'
                result = subprocess.run([bash, "-c", command], cwd=root, capture_output=True,
                                        env=dict(os.environ, ACTION=action, V1_PYTHON="./fake"))
                self.assertEqual(result.returncode, 17 if action == "fail" else 0, result.stderr)
                suite, = root.glob("pathvqa/outputs/*/WG/w3_controls_*")
                order = (suite / "order.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(order, [f"pathvqa_{m}_seed{s}" for m in ("v18_private", "c_no_visual")
                                         for s in (44, 45, 46)])
                done = [name for name in order if (suite / name / "exit_status.txt").is_file()
                        and "stage=completed" in (suite / name / "exit_status.txt").read_text()]
                self.assertEqual(len(done), expected)
                if expected == 4:
                    self.assertEqual(done, order[:1] + order[3:])

    def test_variants(self):
        torch.manual_seed(44)
        parent = VisualSelectionPrefixModel(_Base().bfloat16())
        parent.install_wg("w3")
        rng = torch.random.get_rng_state()
        reference = dict(parent.named_parameters())
        for mode, total in (("v18_private", 1901827), ("c_no_visual", 1846531)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                parse_training_args(("--visual-prompt-mode " + mode +
                    " --wg-variant w3 --answer-90-10 --correct-loss-accumulation"
                    " --read-write-learning-rate 3e-4 --epochs 5 --save-epochs 3 4 5"
                    " --experiment-name stub --output-dir stub").split())
                model = build(mode)
                self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
                for name, p in model.named_parameters():
                    if p.requires_grad and name in reference:
                        self.assertTrue(torch.equal(p, reference[name]), name)
                self.assertEqual(sum(model._audit_parameters().values()), total)
                trainer = V1Trainer.__new__(V1Trainer)
                trainer.model, trainer.optimizer, trainer.head_learning_rates = model, None, None
                trainer.read_write_learning_rate, trainer.visual_av10_learning_rate = 3e-4, 1e-4
                opt = trainer.create_optimizer()
                groups = {g["group_name"]: g for g in opt.param_groups}
                private = mode == "v18_private"
                for name, rate in (("visual_s8", 3e-5), ("visual_av10", 1e-4)):
                    self.assertEqual(name in groups, private)
                    if private:
                        self.assertEqual(groups[name]["lr"], rate)
                        ps = groups[name]["params"]
                        self.assertEqual(len({p.data_ptr() for p in ps}), 3)
                        self.assertFalse(torch.equal(ps[1], ps[2]))
                seen = []
                for idx in (5, 11, 17):
                    layer = model.base_model.model.visual.blocks[idx]
                    getattr(layer, "block", layer).register_forward_hook(
                        lambda m, a, y: seen.append(y.shape[0]))
                batch = _batch()
                batch["pixel_values"] = batch["pixel_values"].bfloat16()
                model.diagnostic_capture_features = True
                model.diagnostic_probe = {}
                model(**batch).loss.backward()
                self.assertEqual(seen, [26 if private else 8] * 3)
                for layer in (5, 11, 17):
                    self.assertEqual(model.diagnostic_probe["features"][layer].shape, (8, 1024))
                for name, p in model.named_parameters():
                    if name.startswith("visual_"):
                        self.assertGreater(p.grad.norm().item(), 0)
                opt.step()
                model.save_v1(folder)
                base = _Base().bfloat16()
                base.load_state_dict(model.base_model.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module+".AutoProcessor.from_pretrained"), patch(
                        module+".AutoModelForImageTextToText.from_pretrained", return_value=base):
                    restored = VisualSelectionPrefixInterface(folder, "stub").model
                self.assertEqual(restored.ablation_mode, mode)
                self.assertEqual(restored.wg_variant, "w3")
                torch.testing.assert_close(restored(**batch).loss, model.eval()(**batch).loss)
