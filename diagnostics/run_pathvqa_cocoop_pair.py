"""Run the PathVQA CoCoOp pair or the matched baseline seed extensions."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path("pathvqa/outputs/阶段一/WG")
WIDTHS = ((354, 1866594), (160, 873120))
EPOCHS = (3, 4, 5)
SEED_RUNS = (("h354", 45), ("h354", 46), ("r2", 45), ("r2", 46))
PAIR_RUNS = tuple((f"h{width}", 44) for width, _ in WIDTHS)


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


def evaluate_result(folder, checkpoint, backend):
    path = folder / "pathvqa_summary.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(backend=backend, split="validation", count=6259,
                    instruction=None, partial_evaluation=False, temperature=0,
                    max_new_tokens=32, answer_mode="raw")
    if any(info[k] != v for k, v in expected.items()) or (
        Path(info["checkpoint"]).resolve() != checkpoint.resolve()
        or info["timing"]["successful_requests"] != 6259
        or not 0 <= info["overall_accuracy"] <= 100
    ):
        raise ValueError(f"Unexpected evaluation: {path}")
    return info["overall_accuracy"]


def run_pair(suite, runs=PAIR_RUNS):
    for method, seed in runs:
        if method == "r2":
            name = f"pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed{seed}"
            backend = "lora"
            module = "pathvqa.train_visual_lora"
            options = ("--target-scope", "full_model", "--last-n-vision-layers", 24, "--rank", 2,
                       "--expected-trainable-parameters", 1769472, "--save-epochs", *EPOCHS,
                       "--batch-size", 1, "--gradient-accumulation", 32, "--learning-rate", "1e-4")
        else:
            width = int(method.removeprefix("h"))
            name = f"pathvqa_cocoop_style_p20_h{width}_native_5ep_seed{seed}"
            backend = "cocoop-style"
            module = "pathvqa.train_cocoop"
            options = ("--prompt-length", 20, "--bottleneck-dim", width,
                       "--expected-trainable-parameters", dict(WIDTHS)[width],
                       "--batch-size", 2, "--gradient-accumulation", 16,
                       "--prompt-learning-rate", 0.3, "--meta-net-learning-rate", "3e-4")
        output = suite / name
        output.mkdir()
        run_step(suite, output, "train", module,
                 "--dataset", "pathvqa", "--output-dir", output, "--experiment-name", name,
                 "--model-path", "/root/autodl-tmp/model", "--data-root", "/root/autodl-tmp/dataset/pathVQA",
                 "--seed", seed, "--data-seed", 42, "--epochs", 5, "--correct-loss-accumulation", *options)
        scores = {}
        for epoch in EPOCHS:
            checkpoint = output / f"checkpoints/epoch_{epoch}"
            folder = output / f"eval_validation_no_instruction/epoch_{epoch}"
            run_step(suite, output, f"eval_epoch_{epoch}", "pathvqa.pathvqa_official_eval",
                     "--backend", backend, "--base-model", "/root/autodl-tmp/model",
                     "--data-root", "/root/autodl-tmp/dataset/pathVQA",
                     "--checkpoint", checkpoint, "--output-dir", folder, "--split", "validation",
                     "--no-instruction", "--temperature", 0, "--max-new-tokens", 32,
                     "--answer-mode", "raw")
            scores[epoch] = evaluate_result(folder, checkpoint, backend)
            print(now(), name, scores, flush=True)
        best = max(scores, key=lambda e: (scores[e], -e))
        selection = dict(validation=scores, selected_epoch=best, finished=now())
        (output / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
        print(now(), name, "selected", best, flush=True)


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("--extend-seeds", action="store_true")
    extend = parser.parse_args().extend_seeds
    runs = SEED_RUNS if extend else PAIR_RUNS
    prefix = "baseline_seeds" if extend else "cocoop_pair"
    order = ",".join(f"{method}_seed{seed}" for method, seed in runs)
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        suite = ROOT / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
        suite.mkdir()
        print(now(), suite, flush=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        (suite / "config.txt").write_text(
            f"pid={os.getpid()}\ncommit={commit}\norder={order}\nshutdown=0\n", encoding="utf-8")
        status = "failed"
        try:
            run_pair(suite, runs)
            (suite / "current").write_text("completed\n", encoding="utf-8")
            status = "completed"
        finally:
            (suite / "exit_status.txt").write_text(
                f"stage={status}\nfinished={now()}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
