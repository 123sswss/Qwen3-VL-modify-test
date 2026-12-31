"""Run the two native-supervision PathVQA CoCoOp controls in order."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path("pathvqa/outputs/阶段一/WG")
WIDTHS = ((354, 1866594), (160, 873120))
EPOCHS = (3, 4, 5)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_step(suite, output, stage, module, *args):
    if (suite / "STOP").exists():
        raise RuntimeError("STOP requested")
    current = f"{output.name}/{stage}"
    (suite / "current").write_text(current + "\n", encoding="utf-8")
    cmd = [sys.executable, "-u", "-m", module, *map(str, args)]
    print(now(), current, cmd, flush=True)
    with (output / f"{stage}.log").open("x", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def evaluate_result(folder, checkpoint):
    path = folder / "pathvqa_summary.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(backend="cocoop-style", split="validation", count=6259,
                    instruction=None, partial_evaluation=False, temperature=0,
                    max_new_tokens=32, answer_mode="raw")
    if any(info[k] != v for k, v in expected.items()) or (
        Path(info["checkpoint"]).resolve() != checkpoint.resolve()
        or info["timing"]["successful_requests"] != 6259
        or not 0 <= info["overall_accuracy"] <= 100
    ):
        raise ValueError(f"Unexpected evaluation: {path}")
    return info["overall_accuracy"]


def run_pair(suite):
    for width, count in WIDTHS:
        name = f"pathvqa_cocoop_style_p20_h{width}_native_5ep_seed44"
        output = suite / name
        output.mkdir()
        run_step(suite, output, "train", "pathvqa.train_cocoop",
                 "--dataset", "pathvqa", "--output-dir", output, "--experiment-name", name,
                 "--prompt-length", 20, "--bottleneck-dim", width,
                 "--expected-trainable-parameters", count, "--epochs", 5,
                 "--seed", 44, "--data-seed", 42, "--batch-size", 2,
                 "--gradient-accumulation", 16, "--correct-loss-accumulation",
                 "--prompt-learning-rate", 0.3, "--meta-net-learning-rate", "3e-4")
        scores = {}
        for epoch in EPOCHS:
            checkpoint = output / f"checkpoints/epoch_{epoch}"
            folder = output / f"eval_validation_no_instruction/epoch_{epoch}"
            run_step(suite, output, f"eval_epoch_{epoch}", "pathvqa.pathvqa_official_eval",
                     "--backend", "cocoop-style", "--base-model", "/root/autodl-tmp/model",
                     "--data-root", "/root/autodl-tmp/dataset/pathVQA",
                     "--checkpoint", checkpoint, "--output-dir", folder, "--split", "validation",
                     "--no-instruction", "--temperature", 0, "--max-new-tokens", 32,
                     "--answer-mode", "raw")
            scores[epoch] = evaluate_result(folder, checkpoint)
            print(now(), name, scores, flush=True)
        best = max(scores, key=lambda e: (scores[e], -e))
        selection = dict(validation=scores, selected_epoch=best, finished=now())
        (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(now(), name, "selected", best, flush=True)


def main():
    import fcntl

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        suite = ROOT / f"cocoop_pair_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
        suite.mkdir()
        print(now(), suite, flush=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        (suite / "config.txt").write_text(
            f"pid={os.getpid()}\ncommit={commit}\norder=h354,h160\nshutdown=0\n", encoding="utf-8")
        status = "failed"
        try:
            run_pair(suite)
            (suite / "current").write_text("completed\n", encoding="utf-8")
            status = "completed"
        finally:
            (suite / "exit_status.txt").write_text(
                f"stage={status}\nfinished={now()}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
