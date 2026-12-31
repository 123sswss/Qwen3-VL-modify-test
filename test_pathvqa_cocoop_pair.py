"""CPU-only queue contract. No model or dataset loading."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diagnostics import run_pathvqa_cocoop_pair as pair


class PairTest(unittest.TestCase):
    def test_sequence_and_selection(self):
        self.check_sequence(pair.PAIR_RUNS, [(354, 44), (160, 44)])

    def test_extended_seeds(self):
        self.check_sequence(pair.SEED_RUNS, [(354, 45), (354, 46), (None, 45), (None, 46)])

    def check_sequence(self, runs, expected):
        calls = []

        def stub(cmd, **kwargs):
            calls.append(cmd)
            if cmd[3] in ("pathvqa.train_cocoop", "pathvqa.train_visual_lora"):
                return
            folder = Path(cmd[cmd.index("--output-dir") + 1])
            folder.mkdir(parents=True)
            summary = dict(backend=cmd[cmd.index("--backend")+1], split="validation", count=6259,
                           timing={"successful_requests": 6259}, temperature=0, instruction=None,
                           partial_evaluation=False, max_new_tokens=32, answer_mode="raw",
                           checkpoint=cmd[cmd.index("--checkpoint") + 1],
                           overall_accuracy=58 if folder.name == "epoch_3" else 60)
            (folder / "pathvqa_summary.json").write_text(json.dumps(summary), encoding="utf-8")

        with TemporaryDirectory() as tmp, patch.object(pair.subprocess, "run", stub):
            pair.run_pair(Path(tmp), runs)
            self.assertEqual(len(calls), 4 * len(expected))
            for index, (width, seed) in enumerate(expected):
                start = 4 * index
                train = calls[start]
                if width:
                    self.assertEqual(train[3], "pathvqa.train_cocoop")
                    opts = [("--bottleneck-dim", width), ("--batch-size", 2), ("--gradient-accumulation", 16),
                            ("--expected-trainable-parameters", 1866594 if width == 354 else 873120)]
                else:
                    self.assertEqual(train[3], "pathvqa.train_visual_lora")
                    opts = [("--rank", 2), ("--target-scope", "full_model"), ("--learning-rate", "1e-4"),
                            ("--batch-size", 1), ("--gradient-accumulation", 32),
                            ("--expected-trainable-parameters", 1769472)]
                    self.assertIn("--save-epochs 3 4 5", " ".join(train))
                for key, value in opts + [("--seed", seed), ("--data-seed", 42), ("--epochs", 5)]:
                    self.assertEqual(train[train.index(key)+1], str(value))
                self.assertIn("--correct-loss-accumulation", train)
                self.assertNotIn("--answer-90-10", train)
                root = Path(train[train.index("--output-dir")+1])
                for i, epoch in enumerate((3, 4, 5), 1):
                    args = calls[start+i]
                    self.assertEqual(args[3], "pathvqa.pathvqa_official_eval")
                    self.assertEqual(args[args.index("--split")+1], "validation")
                    self.assertEqual(args[args.index("--backend")+1], "cocoop-style" if width else "lora")
                    self.assertIn("--no-instruction", args)
                    self.assertEqual(args[args.index("--max-new-tokens")+1], "32")
                    self.assertEqual(Path(args[args.index("--checkpoint")+1]), root / f"checkpoints/epoch_{epoch}")
                self.assertEqual(json.loads((root / "selection.json").read_text(encoding="utf-8"))["selected_epoch"], 4)

    def test_stop_on_error(self):
        with TemporaryDirectory() as tmp, patch.object(pair.subprocess, "run", side_effect=RuntimeError) as run:
            with self.assertRaises(RuntimeError):
                pair.run_pair(Path(tmp))
            self.assertEqual(run.call_count, 1)
