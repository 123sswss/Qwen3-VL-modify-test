"""CPU checks for the seed44 SLAKE-English validation queue."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from diagnostics import run_slake_en_main44 as q


class Main44Test(unittest.TestCase):
    def test_protocol_and_reuse(self):
        calls = []

        def fake(suite, output, stage, module, *args):
            calls.append((module, stage))
            cmd = list(map(str, args))
            def get(key):
                return cmd[cmd.index(key) + 1]
            if stage == "train":
                self.assertEqual((get("--dataset"), get("--epochs"), get("--seed"), get("--data-seed")),
                                 ("slake", "5", "44", "42"))
                self.assertIn("--slake-english", cmd)
                self.assertIn("--correct-loss-accumulation", cmd)
                self.assertNotIn("--answer-90-10", cmd)
                self.assertEqual(int(get("--batch-size")) * int(get("--gradient-accumulation")), 32)
                if module == "pathvqa.train_visual_lora":
                    self.assertEqual((get("--rank"), get("--target-scope")), ("2", "full_model"))
                else:
                    self.assertEqual((get("--prompt-length"), get("--bottleneck-dim")), ("20", "354"))
                return
            self.assertEqual(module, "slake.slake_official_eval")
            self.assertEqual((get("--language"), get("--expected-split")), ("en", "validation"))
            self.assertEqual(get("--questions"), str(q.DATA / "validation.json"))
            self.assertIn("--no-instruction", cmd)
            self.assertEqual((get("--temperature"), get("--max-new-tokens"), get("--answer-mode")),
                             ("0", "32", "raw"))
            epoch = stage[-1]
            method = next(k for k, v in q.NAMES.items() if v == output.name)
            self.assertEqual(get("--backend"), q.BACKENDS[method])
            source = q.SOURCE if method == "w3" else output
            self.assertEqual(Path(get("--checkpoint")), source / f"checkpoints/epoch_{epoch}")

        with TemporaryDirectory() as tmp, patch.object(q, "preflight", return_value=863), \
             patch.object(q, "run_step", fake), patch.object(q, "check_baseline"), \
             patch.object(q, "score", side_effect=[862,863,810,811,812,815,814,813]):
            root = Path(tmp)
            q.run(root)
            self.assertEqual(len(calls), 10)
            self.assertEqual(calls[2], ("pathvqa.train_visual_lora", "train"))
            self.assertEqual(calls[6], ("pathvqa.train_cocoop", "train"))
            for method, epoch in (("w3", 4), ("r2", 5), ("h354", 3)):
                record = json.loads((root / q.NAMES[method] / "selection.json").read_text(encoding="utf-8"))
                self.assertEqual(record["selected_epoch"], epoch)
                if method == "w3":
                    self.assertEqual(record["evaluations"]["5"], str(q.REUSED))

    def test_wrong_template(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            summary = dict(backend="lora", language="en", expected_split="validation", total=1053,
                           missing_predictions=0, extra_predictions=0, partial_evaluation=False,
                           instruction=None, max_new_tokens=32, temperature=0, answer_mode="raw",
                           metric="slake_vqa_normalized_exact_match", checkpoint=str(folder),
                           questions=str(q.DATA / "validation.json"), correct=800,
                           timing=dict(successful_requests=1053))
            p = folder / "slake_summary.json"
            p.write_text(json.dumps(summary), encoding="utf-8")
            self.assertEqual(q.score(folder, folder, "lora"), 800)
            summary["instruction"] = "language-aware-short-answer"
            p.write_text(json.dumps(summary), encoding="utf-8")
            with self.assertRaises(ValueError):
                q.score(folder, folder, "lora")

    def test_stop_on_failure(self):
        with TemporaryDirectory() as tmp, patch.object(q, "preflight", return_value=863), \
             patch.object(q, "run_step", side_effect=RuntimeError) as step:
            with self.assertRaises(RuntimeError):
                q.run(Path(tmp))
            self.assertEqual(step.call_count, 1)
