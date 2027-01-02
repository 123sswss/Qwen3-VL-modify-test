"""CPU checks for the one-shot queue handoff."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagnostics import run_single17_fixedgate as q


class FixedGateQueueTest(unittest.TestCase):
    def test_parent(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "current").write_text("completed\n", encoding="utf-8")
            status = p / "exit_status.txt"
            status.write_text("stage=failed\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                q.require_success(p)
            status.write_text("stage=completed\n", encoding="utf-8")
            records = p / "selection.json"
            records.write_text("{}", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                q.require_success(p)
            records.write_text(json.dumps({q.name(*job): {} for job in q.JOBS}), encoding="utf-8")
            q.require_success(p)
            (p / "STOP").touch()
            with self.assertRaises(RuntimeError):
                q.require_success(p)

    def test_commands(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(q,"run_step") as step, \
             patch.object(q,"check_training"), patch.object(q,"correct",side_effect=[3800,3810,3810]):
            p = Path(folder)
            q.run(p)
            self.assertEqual([c.args[2] for c in step.call_args_list],
                             ["train", "eval_epoch_3", "eval_epoch_4", "eval_epoch_5"])
            train = list(map(str, step.call_args_list[0].args[3:]))
            for args in ("--single17", "--visual-prompt-mode c_gate", "--model-seed 44",
                         "--epochs 5 --save-epochs 3 4 5", "--read-write-learning-rate 3e-4",
                         "--answer-90-10", "--wg-variant w3", "--correct-loss-accumulation"):
                self.assertIn(args, " ".join(train))
            for i, call in enumerate(step.call_args_list[1:], 3):
                cmd = list(map(str, call.args[3:]))
                self.assertIn("--no-instruction", cmd)
                self.assertEqual(cmd[cmd.index("--split")+1], "validation")
                self.assertEqual(Path(cmd[cmd.index("--checkpoint")+1]), p/q.EXPERIMENT/f"checkpoints/epoch_{i}")
            result = json.loads((p/q.EXPERIMENT/"selection.json").read_text(encoding="utf-8"))
            self.assertEqual(result["selected_epoch"], 4)

    def test_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "STOP").touch()
            with self.assertRaisesRegex(RuntimeError, "STOP"):
                q.run(p)
