"""Exercise the overnight queue using tiny files and no model imports."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from diagnostics import pathvqa_p30_selection as pick


def summary(folder, source, epoch, instruction=None):
    folder.mkdir(parents=True, exist_ok=True)
    data = dict(split="validation", count=6259, instruction=instruction, temperature=0,
                max_new_tokens=32, partial_evaluation=False, answer_mode="raw",
                timing={"successful_requests": 6259}, overall_accuracy=60 if epoch == 5 else 61,
                backend="lora" if source == pick.LORA else "visual-selection-prefix",
                checkpoint=str(source / f"checkpoints/epoch_{epoch}"))
    (folder / "pathvqa_summary.json").write_text(json.dumps(data), encoding="utf-8")


class SelectionTest(unittest.TestCase):
    def test_wrong_instruction_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary(root, root, 3, "short-answer")
            with self.assertRaises(ValueError):
                pick.score(root, root, 3)
            summary(root, root, 3)
            with self.assertRaises(ValueError):
                pick.score(root, root, 4)

    def test_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(__file__).resolve().parent
            shutil.copyfile(repo / "run_w3_controls.sh", Path(tmp) / "queue.sh")
            for runs in pick.sources(Path("future")).values():
                for seed, source in runs.items():
                    if source.parent == Path("future"):
                        continue
                    root = Path(tmp) / source
                    root.mkdir(parents=True)
                    summary(Path(tmp) / pick.fifth(source), source, 5)
                    (root / "train_report.json").write_text(
                        json.dumps(dict(seed=seed, data_seed=42, epochs=5)), encoding="utf-8")
                    for epoch in (3, 4):
                        folder = root / f"checkpoints/epoch_{epoch}"
                        folder.mkdir(parents=True)
                        names = (("adapter_config.json", "adapter_model.safetensors") if source == pick.LORA
                                 else ("visual_selection_prefix_config.json", "visual_selection_prefix.pt"))
                        for name in names:
                            (folder / name).write_bytes(b"stub")
            bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
            cmd = """
flock() { return 0; }
git() { echo test; }
stub() {
  if [[ $1 == -B ]]; then "$REAL_PY" "$@"
  elif [[ $1 == -m ]]; then
    echo "$*" >> calls
    if [[ $2 == pathvqa.pathvqa_official_eval ]]; then
      "$REAL_PY" -B -c 'import sys
from test_pathvqa_p30_selection import summary, Path
a=sys.argv
c=Path(a[a.index("--checkpoint")+1])
summary(Path(a[a.index("--output-dir")+1]), c.parent.parent, int(c.name[-1]))' "$@"
    fi
  fi
}
source queue.sh p30_confirm
"""
            env = dict(os.environ, V1_PYTHON="stub", PYTHONPATH=str(repo), REAL_PY=Path(sys.executable).as_posix(),
                       PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")
            run = subprocess.run([bash, "-c", cmd], cwd=tmp, capture_output=True, env=env)
            self.assertEqual(run.returncode, 0, (run.stdout, run.stderr))
            config, = (Path(tmp) / pick.WG).glob("w3_controls_*/config.txt")
            suite = config.parent
            calls = (Path(tmp) / "calls").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls), 18)
            for i, seed in ((0, 45), (2, 46)):
                for flag in ("--w3-screen h2_p30", f"--model-seed {seed}", "--answer-90-10",
                             "--epochs 5 --save-epochs 3 4 5", "--read-write-learning-rate 3e-4"):
                    self.assertIn(flag, calls[i])
                self.assertIn(f"p30_seed{seed}/checkpoints/epoch_5", calls[i+1])
            for call in [calls[1], *calls[3:]]:
                for flag in ("--no-instruction", "--split validation", "--temperature 0",
                             "--max-new-tokens 32", "--answer-mode raw"):
                    self.assertIn(flag, call)
            index = 4
            for mode, runs in pick.sources(suite).items():
                selected = json.loads((suite / mode / "selection.json").read_text(encoding="utf-8"))
                for seed in runs:
                    self.assertEqual(selected[str(seed)]["selected_epoch"], 3)
                    for epoch in (3, 4):
                        self.assertIn(f"/{mode}/seed{seed}/epoch_{epoch}", calls[index])
                        self.assertIn("--backend lora" if mode == "select_lora_r2" else
                                      "--backend visual-selection-prefix", calls[index])
                        index += 1
            self.assertIn("shutdown=0", (suite / "config.txt").read_text(encoding="utf-8"))
