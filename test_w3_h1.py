"""CPU dry run of the PathVQA H1 queue and optimizer partition."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from pathvqa.train_visual_selection_prefix import (
    AnswerTrainer, construct_with_v0_initialization_audit, parse_training_args,
)
from test_w3_read_layouts import backbone


class H1Test(unittest.TestCase):
    def test_queue_and_optimizer(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            shutil.copyfile(Path(__file__).with_name("run_w3_controls.sh"), tmp/"queue.sh")
            cmd = ('flock() { return 0; }; git() { echo test; }; '
                   'stub() { if [[ $1 == -m ]]; then echo "$*" >> calls; fi; }; source queue.sh h1')
            proc = subprocess.run([bash, "-c", cmd], cwd=folder, capture_output=True,
                                  env=dict(os.environ, V1_PYTHON="stub"))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            calls = (tmp/"calls").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 6)
            model = construct_with_v0_initialization_audit(backbone(), 44, tmp)
            model.install_wg("w3")
            self.assertEqual(sum(model._audit_parameters().values()), 1864963)
            for i, lr in enumerate((1e-4, 2e-4, 5e-4)):
                args, cfg, _, save = parse_training_args(calls[2*i].split()[2:])
                self.assertEqual((args.model_seed, args.epochs, save), (44, 5, (3, 4, 5)))
                self.assertTrue(args.correct_loss_accumulation and args.answer_90_10)
                self.assertEqual(cfg, {"read_write_learning_rate": lr})
                self.assertIn(f"lr{int(lr*10000)}e4_5ep", args.experiment_name)
                for flag in ("--no-instruction", "--split validation", "--temperature 0",
                             "--max-new-tokens 32", "--answer-mode raw",
                             f"{args.output_dir.name}/checkpoints/epoch_5 "):
                    self.assertIn(flag, calls[2*i+1])
                trainer = object.__new__(AnswerTrainer)
                trainer.optimizer = None
                trainer.model = model
                trainer.read_write_learning_rate = args.read_write_learning_rate
                trainer.visual_av10_learning_rate = args.visual_av10_learning_rate
                trainer.head_learning_rates = args.head_learning_rates
                opt = trainer.create_optimizer()
                groups = {g["group_name"]: g for g in opt.param_groups}
                self.assertEqual({k:g["lr"] for k,g in groups.items()}, {
                    "p20": 0.3, "question_context": 1e-4, "maps": 1e-4,
                    "layer_condition": 1e-4, "visual_s8": 3e-5, "visual_av10": 1e-4,
                    "value_projection": lr, "prefix_output": lr,
                })
                for name, module in (("value_projection", model.value_blocks),
                                     ("prefix_output", model.prefix_output)):
                    self.assertEqual(set(groups[name]["params"]), set(module.parameters()))
