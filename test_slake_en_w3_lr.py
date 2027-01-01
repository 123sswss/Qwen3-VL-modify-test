"""CPU queue checks for the SLAKE-English learning-rate sweep."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagnostics import run_slake_en_w3_lr as lr


class SweepTest(unittest.TestCase):
    def test_order_and_reference_tie(self):
        calls = []

        def fake(suite, output, stage, module, *args):
            calls.append(module)
            cmd = list(map(str, args))

            def value(flag):
                return cmd[cmd.index(flag) + 1]

            if stage == "train":
                rate = value("--w3-h1-lr")
                self.assertEqual(rate, ("1e-4", "2e-4", "3e-4", "5e-4")[len(calls)//2])
                self.assertEqual((value("--dataset"), value("--model-seed"), value("--wg-variant")),
                                 ("slake", "44", "w3"))
                for option in ("--slake-english", "--answer-90-10", "--correct-loss-accumulation"):
                    self.assertIn(option, cmd)
                self.assertIn("--epochs 5 --save-epochs 3 4 5", " ".join(cmd))
                rates = dict(value_projection=float(rate), prefix_output=float(rate))
                report = dict(dataset="SLAKE", languages="en", training_examples=4918, train_split="train",
                              model_seed=44, data_seed=42, epochs=5, saved_epochs=[3, 4, 5],
                              visual_prompt_mode="split18", total_trainable_parameters=1864963,
                              read_write_learning_rate=float(rate), optimizer=dict(group_learning_rates=rates))
                (output / "train_report.json").write_text(json.dumps(report), encoding="utf-8")
            else:
                self.assertNotIn("--no-instruction", cmd)
                self.assertNotIn("--instruction", cmd)
                self.assertEqual(Path(value("--checkpoint")), output / "checkpoints/epoch_5")
                folder = Path(value("--output-dir"))
                folder.mkdir(parents=True)
                summary = dict(backend=value("--backend"), language=value("--language"),
                               expected_split=value("--expected-split"), questions=value("--questions"),
                               checkpoint=value("--checkpoint"), total=1053, missing_predictions=0,
                               extra_predictions=0, partial_evaluation=False, correct=850,
                               instruction="language-aware-short-answer", temperature=float(value("--temperature")),
                               answer_mode=value("--answer-mode"), max_new_tokens=int(value("--max-new-tokens")),
                               metric="slake_vqa_normalized_exact_match")
                (folder / "slake_summary.json").write_text(json.dumps(summary), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp, patch.object(lr, "run_step", fake):
            lr.sweep(Path(tmp))
            self.assertEqual(calls, ["pathvqa.train_visual_selection_prefix", "slake.slake_official_eval"] * 4)
            result = json.loads((Path(tmp) / "selection.json").read_text(encoding="utf-8"))
            self.assertEqual(result["selected_rate"], "3e-4")

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(lr, "run_step", side_effect=RuntimeError) as run:
            with self.assertRaises(RuntimeError):
                lr.sweep(Path(tmp))
            self.assertEqual(run.call_count, 1)
