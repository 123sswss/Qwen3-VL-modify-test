import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
from pathvqa.train_visual_selection_prefix import construct_with_v0_initialization_audit, parse_training_args
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from slake.visual_selection_offset import _Visual18Block
from test_visual_selection_offset import _Base, _Block
from test_visual_selection_prefix_direct import _batch


def backbone():
    base = _Base()
    base.model.visual.blocks.extend(_Block() for _ in range(6))
    return base


class ReadLayoutTest(unittest.TestCase):
    def test_training_and_reload(self):
        for layout in (None, "7_15_23", "11_11_11", "5_5_5"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as folder:
                torch.manual_seed(44)
                model = construct_with_v0_initialization_audit(
                    backbone(), 44, Path(folder), w3_read_layout=layout)
                model.install_wg("w3")
                active = {k: p for k, p in model.named_parameters() if p.requires_grad}
                if layout is None:
                    reference = active
                    continue
                self.assertEqual(active.keys(), reference.keys())
                self.assertEqual(sum(p.numel() for p in active.values()), 1864963)
                for k, p in active.items():
                    self.assertTrue(torch.equal(p, reference[k]), k)
                self.assertEqual([i for i, b in enumerate(model.base_model.model.visual.blocks)
                                  if isinstance(b, _Visual18Block)], [17])
                layers = tuple(map(int, layout.split("_")))
                self.assertEqual(model.selection_layers, layers)
                inputs = []
                for head in model.key_norms:
                    head.register_forward_pre_hook(lambda m, a: inputs.append(a[0].detach()))
                model.diagnostic_capture_features = True
                model.diagnostic_probe = {}
                batch = _batch()
                model(**batch).loss.backward()
                probe = model.diagnostic_probe
                self.assertEqual(set(probe["features"]), {*layers, "value"})
                self.assertEqual(len(inputs), 3)
                for i, layer in enumerate(layers):
                    torch.testing.assert_close(inputs[i], probe["features"][layer])
                    key = f"map{layer}" if len(set(layers)) == 3 else f"map{layer}_head{i}"
                    self.assertIn(key, probe)
                    for heads in (model.query_heads, model.key_heads, model.value_blocks):
                        self.assertGreater(heads[i].weight.grad.norm().item(), 0)
                for p in (model.visual_s8, model.visual_av10, model.layer_gate.weight):
                    self.assertGreater(p.grad.norm().item(), 0)
                model.save_v1(folder)
                base = backbone()
                base.load_state_dict(model.base_model.state_dict())
                module = "slake.visual_selection_prefix_interface"
                with patch(module+".AutoProcessor.from_pretrained"), patch(
                        module+".AutoModelForImageTextToText.from_pretrained", return_value=base):
                    restored = VisualSelectionPrefixInterface(folder, "stub").model
                self.assertEqual(restored.selection_layers, layers)
                self.assertEqual(restored.wg_variant, "w3")
                torch.testing.assert_close(restored(**batch).loss, model.eval()(**batch).loss)

    def test_queue_and_cli(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        with tempfile.TemporaryDirectory() as folder:
            shutil.copyfile(Path(__file__).with_name("run_w3_controls.sh"), Path(folder)/"queue.sh")
            cmd = ('flock() { return 0; }; git() { echo test; }; '
                   'stub() { if [[ $1 == -m ]]; then echo "$*" >> calls; fi; }; source queue.sh layers3')
            proc = subprocess.run([bash, "-c", cmd], cwd=folder, capture_output=True,
                                  env=dict(os.environ, V1_PYTHON="stub"))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            calls = (Path(folder)/"calls").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 6)
            for i, layout in enumerate(("7_15_23", "11_11_11", "5_5_5")):
                args, *_ = parse_training_args(calls[2*i].split()[2:])
                self.assertEqual((args.w3_read_layout, args.model_seed, args.epochs), (layout, 44, 5))
                self.assertIn("--no-instruction", calls[2*i+1])
                self.assertIn("--split validation", calls[2*i+1])
