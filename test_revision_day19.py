"""CPU-only schedule and guard checks for the overnight revision queue."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diagnostics import run_revision_day19 as q


class QueueTest(unittest.TestCase):
    def test_full_queue(self):
        calls = []
        def step(suite, output, stage, module, *args):
            cmd = list(map(str, args))
            def arg(flag):
                return cmd[cmd.index(flag)+1]
            calls.append((output.name, stage))
            method, seed = next(job for job in q.JOBS if q.name(*job) == output.name)
            if stage == "train":
                self.assertNotIn((method, seed), q.REUSE)
                self.assertEqual(arg("--epochs"), "5")
                self.assertEqual(int(arg("--batch-size")) * int(arg("--gradient-accumulation")), 32)
                self.assertIn("--correct-loss-accumulation", cmd)
                self.assertEqual("--slake-english" in cmd, method in q.slake.BACKENDS)
                if method in ("r2", "h354"):
                    self.assertEqual(arg("--seed"), str(seed))
                    self.assertNotIn("--answer-90-10", cmd)
                else:
                    self.assertEqual(arg("--model-seed"), str(seed))
                    self.assertIn("--answer-90-10", cmd)
                    if method == "w3":
                        self.assertEqual(arg("--w3-h1-lr"), "5e-4")
                    else:
                        self.assertIn("--" + method, cmd)
                        self.assertEqual(arg("--read-write-learning-rate"), "3e-4")
                return
            self.assertIn("--no-instruction", cmd)
            self.assertEqual((arg("--max-new-tokens"), arg("--temperature"), arg("--answer-mode")),
                             ("32", "0", "raw"))
            if method in q.slake.BACKENDS:
                self.assertEqual((arg("--expected-split"), arg("--language")), ("validation", "en"))
            else:
                self.assertEqual(arg("--split"), "validation")
            source = q.REUSE.get((method, seed), output)
            self.assertEqual(Path(arg("--checkpoint")), source / f"checkpoints/epoch_{stage[-1]}")
            if source != output:
                self.assertNotEqual(stage, "eval_epoch_5")

        with TemporaryDirectory() as tmp, patch.object(q, "run_step", step), \
             patch.object(q, "check_source"), patch.object(q, "correct", return_value=800):
            root = Path(tmp)
            q.run(root)
            records = json.loads((root / "selection.json").read_text(encoding="utf-8"))
            self.assertEqual(len(records), 18)
            self.assertTrue(all(x["selected_epoch"] == 3 for x in records.values()))
            self.assertEqual([name for name, stage in calls if stage == "train"],
                             [q.name(m,s) for s in (45,46) for m in ("w3","r2","h354")] +
                             [q.name(m,s) for m in ("single17","triple17") for s in (45,46)])
            self.assertEqual(sum(stage != "train" for _,stage in calls), 46)
            for job, source in q.REUSE.items():
                self.assertEqual(Path(records[q.name(*job)]["evaluations"]["5"]), q.folder_for(source, 5))
                with self.assertRaises(ValueError):
                    q.train_command(*job, root)

    def test_preflight_before_first_step(self):
        with TemporaryDirectory() as tmp, patch.object(q, "check_source", side_effect=ValueError), \
             patch.object(q, "run_step") as step:
            with self.assertRaises(ValueError):
                q.run(Path(tmp))
            step.assert_not_called()

    def test_stop_marker(self):
        with TemporaryDirectory() as tmp, patch.object(q, "preflight"):
            (Path(tmp) / "STOP").touch()
            with self.assertRaisesRegex(RuntimeError, "STOP"):
                q.run(Path(tmp))
