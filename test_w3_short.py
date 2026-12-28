"""CPU tests of optimizer schedules and the four-run queue, without model loading."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import torch
from transformers import get_linear_schedule_with_warmup
from pathvqa.train_visual_selection_prefix import AnswerTrainer, parse_training_args
from pathvqa.w3_short_schedule import group_schedule


class W3ShortTest(unittest.TestCase):
    def test_schedules(self):
        names = ["question_context", "visual_av10", "prefix_output", "p20",
                 "visual_s8", "layer_condition", "maps", "value_projection"]
        for total, warmup, end in [(1230, 37, 796), (1845, 56, 816)]:
            for variant in ("A", "B"):
                trainer = object.__new__(AnswerTrainer)
                trainer.args = SimpleNamespace(
                    get_warmup_steps=lambda _: warmup, lr_scheduler_type="linear",
                    lr_scheduler_kwargs={})
                trainer.short_schedule = variant
                trainer.lr_scheduler = None
                trainer.optimizer = torch.optim.SGD(
                    [{"params": [torch.nn.Parameter(torch.zeros(()))], "group_name": n}
                     for n in names], lr=1.0)
                sched = trainer.create_scheduler(total)
                self.assertIs(sched, trainer.create_scheduler(total))
                ref_opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))], lr=1.0)
                ref = get_linear_schedule_with_warmup(ref_opt, warmup, total)
                for step in range(total + 1):
                    for name, lr in zip(names, sched.get_last_lr(), strict=True):
                        if variant == "A" or name in ("p20", "visual_s8", "visual_av10"):
                            self.assertEqual(lr, ref.get_last_lr()[0])
                        else:
                            self.assertAlmostEqual(lr, min(step/93, 1, (total-step)/(total-end)))
                    trainer.optimizer.step()
                    sched.step()
                    ref_opt.step()
                    ref.step()
        with self.assertRaises(ValueError):
            group_schedule(names, 3075, "B")
        with self.assertRaises(ValueError):
            group_schedule(names[:-1], 1230, "B")

    def test_queue(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            shutil.copyfile(Path(__file__).with_name("run_w3_short.sh"), tmp / "queue.sh")
            root = tmp / "pathvqa/outputs/阶段一/WG"
            prev = root / "w3_controls_20261228_111929_564587"
            last = prev / "pathvqa_read_11_11_11_seed44"
            ev = last / "eval_validation_no_instruction/epoch_5"
            ev.mkdir(parents=True)
            (root / ".run.lock").touch()
            (prev / "config.txt").touch()
            (prev / "STOP").touch()
            (ev / "pathvqa_summary.json").write_text("{}", encoding="utf-8")
            (prev / "exit_status.txt").write_text("stage=stopped\nexit_code=130\n", encoding="utf-8")
            cmd = ('flock() { return 0; }; git() { echo test; }; '
                   'stub() { if [[ $1 == -m ]]; then echo "$*" >> calls; '
                   'if [[ $FAIL == 1 ]]; then return 9; fi; fi; }; source queue.sh ' + prev.name)

            def run(fail="0"):
                return subprocess.run([bash, "-c", cmd], cwd=tmp, capture_output=True,
                                      env=dict(os.environ, V1_PYTHON="stub", FAIL=fail))

            suite = root / ("short_after_" + prev.name)
            self.assertNotEqual(run().returncode, 0)
            self.assertFalse((tmp / "calls").exists())
            suite.rename(root / "incomplete_previous")
            (last / "exit_status.txt").write_text("stage=completed\nexit_code=0\n", encoding="utf-8")
            self.assertEqual(run("1").returncode, 9)
            self.assertEqual(len((tmp / "calls").read_text(encoding="utf-8").splitlines()), 1)
            suite.rename(root / "failed_train")
            (tmp / "calls").rename(tmp / "failed_calls")
            proc = run()
            self.assertEqual(proc.returncode, 0, proc.stderr)
            calls = (tmp / "calls").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 8)
            for i, (n, variant) in enumerate([(2, "A"), (2, "B"), (3, "A"), (3, "B")]):
                args, _, _, save = parse_training_args(calls[2*i].split()[2:])
                self.assertEqual((args.epochs, args.w3_short_schedule, args.model_seed), (n, variant, 44))
                self.assertEqual(save, tuple(range(1, n+1)))
                self.assertEqual(args.output_dir.name, f"T{n}-{variant}")
                self.assertEqual(args.read_write_learning_rate, 3e-4)
                self.assertTrue(args.answer_90_10 and args.correct_loss_accumulation)
                for part in ("--no-instruction", "--split validation", "--max-new-tokens 32",
                             "--temperature 0", "--answer-mode raw",
                             f"T{n}-{variant}/checkpoints/epoch_{n} "):
                    self.assertIn(part, calls[2*i+1])
            self.assertNotEqual(run().returncode, 0)
