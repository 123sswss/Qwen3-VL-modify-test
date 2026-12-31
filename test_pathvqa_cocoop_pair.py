"""CPU-only queue contract. No model or dataset loading."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diagnostics import run_pathvqa_cocoop_pair as pair


class PairTest(unittest.TestCase):
    def test_sequence_and_selection(self):
        calls = []

        def stub(cmd, **kwargs):
            calls.append(cmd)
            if cmd[3] == "pathvqa.train_cocoop":
                return
            folder = Path(cmd[cmd.index("--output-dir") + 1])
            folder.mkdir(parents=True)
            summary = dict(backend="cocoop-style", split="validation", count=6259,
                           timing={"successful_requests": 6259}, temperature=0, instruction=None,
                           partial_evaluation=False, max_new_tokens=32, answer_mode="raw",
                           checkpoint=cmd[cmd.index("--checkpoint") + 1],
                           overall_accuracy=58 if folder.name == "epoch_3" else 60)
            (folder / "pathvqa_summary.json").write_text(json.dumps(summary), encoding="utf-8")

        with TemporaryDirectory() as tmp, patch.object(pair.subprocess, "run", stub):
            pair.run_pair(Path(tmp))
            self.assertEqual(len(calls), 8)
            for start, width, count in [(0, 354, 1866594), (4, 160, 873120)]:
                train = calls[start]
                for key, value in [("--bottleneck-dim", width), ("--expected-trainable-parameters", count),
                                   ("--seed", 44), ("--data-seed", 42), ("--epochs", 5)]:
                    self.assertEqual(train[train.index(key)+1], str(value))
                self.assertIn("--correct-loss-accumulation", train)
                self.assertNotIn("--answer-90-10", train)
                root = Path(train[train.index("--output-dir")+1])
                for i, epoch in enumerate((3, 4, 5), 1):
                    args = calls[start+i]
                    self.assertEqual(args[3], "pathvqa.pathvqa_official_eval")
                    self.assertEqual(args[args.index("--split")+1], "validation")
                    self.assertEqual(args[args.index("--backend")+1], "cocoop-style")
                    self.assertIn("--no-instruction", args)
                    self.assertEqual(Path(args[args.index("--checkpoint")+1]), root / f"checkpoints/epoch_{epoch}")
                self.assertEqual(json.loads((root / "selection.json").read_text(encoding="utf-8"))["selected_epoch"], 4)

    def test_stop_on_error(self):
        with TemporaryDirectory() as tmp, patch.object(pair.subprocess, "run", side_effect=RuntimeError) as run:
            with self.assertRaises(RuntimeError):
                pair.run_pair(Path(tmp))
            self.assertEqual(run.call_count, 1)
