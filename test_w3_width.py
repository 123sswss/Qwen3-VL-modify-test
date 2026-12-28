import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch

from pathvqa.train_visual_selection_prefix import construct_with_v0_initialization_audit, parse_training_args
from slake.visual_selection_prefix import CONFIG_NAME
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from test_visual_selection_prefix_direct import _batch
from test_w3_read_layouts import backbone


class WidthTest(unittest.TestCase):
    def test_width_training_and_reload(self):
        for width, total in ((128, 2848003), (32, 1373443)):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(44)
                model = construct_with_v0_initialization_audit(backbone(), 44, Path(folder))
                model.install_wg("w3")
                old = dict(model.named_parameters())
                state = torch.get_rng_state()
                model.install_w3_width(width)
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                self.assertEqual(sum(model._audit_parameters().values()), total)
                self.assertEqual(model.prefix_output.in_features, width*3)
                shared = min(width, 64)
                for key, param in model.named_parameters():
                    if key.startswith("value_blocks."):
                        self.assertTrue(torch.equal(param[:shared], old[key][:shared]))
                    elif key == "prefix_output.weight":
                        self.assertTrue(torch.equal(param.view(2560, 3, width)[:, :, :shared],
                                                    old[key].view(2560, 3, 64)[:, :, :shared]))
                    else:
                        self.assertTrue(torch.equal(param, old[key]))
                batch = _batch()
                model(**batch).loss.backward()
                for key in ("prefix_output.weight", "layer_gate.weight",
                            "value_blocks.0.weight", "value_blocks.1.weight", "value_blocks.2.weight"):
                    self.assertGreater(model.first_backward_gradients[key], 0)
                self.assertFalse(any(p.requires_grad for p in model.base_model.parameters()))
                model.save_v1(folder)
                config = json.loads((Path(folder)/CONFIG_NAME).read_text(encoding="utf-8"))
                self.assertEqual((config["block_width"], config["condition_width"]), (width, width*3))
                base = backbone()
                base.load_state_dict(model.base_model.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module+".AutoProcessor.from_pretrained"), patch(
                        module+".AutoModelForImageTextToText.from_pretrained", return_value=base):
                    restored = VisualSelectionPrefixInterface(folder, "stub").model
                self.assertEqual(restored.w3_block_width, width)
                torch.testing.assert_close(restored(**batch).loss, model.eval()(**batch).loss)

    def test_queue(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        with tempfile.TemporaryDirectory() as folder:
            shutil.copyfile(Path(__file__).with_name("run_w3_controls.sh"), Path(folder)/"queue.sh")
            cmd = ('flock() { return 0; }; git() { echo test; }; '
                   'stub() { if [[ $1 == -m ]]; then echo "$*" >> calls; fi; }; source queue.sh h5')
            proc = subprocess.run([bash, "-c", cmd], cwd=folder, capture_output=True,
                                  env=dict(os.environ, V1_PYTHON="stub"))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            calls = (Path(folder)/"calls").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 4)
            for i, width in enumerate((128, 32)):
                args, _, _, save = parse_training_args(calls[2*i].split()[2:])
                self.assertEqual((args.w3_block_width, args.model_seed, args.epochs), (width, 44, 5))
                self.assertEqual((args.wg_variant, args.read_write_learning_rate), ("w3", 3e-4))
                self.assertEqual((save, args.batch_size, args.gradient_accumulation), ((3,4,5), 2, 16))
                self.assertTrue(args.correct_loss_accumulation and args.answer_90_10)
                for part in ("--no-instruction", "--split validation", "--max-new-tokens 32",
                             "--temperature 0", "--answer-mode raw",
                             f"pathvqa_h5_{width}_seed44/checkpoints/epoch_5 "):
                    self.assertIn(part, calls[2*i+1])
