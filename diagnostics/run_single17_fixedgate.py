"""One-shot Single17 with C-gate after a successful revision_day19 queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from diagnostics.run_revision_day19 import (
    ROOT, EPOCHS, JOBS, MODEL, PATH_DATA, name, now, run_step, eval_command, correct, folder_for,
)

EXPERIMENT = "w3_pathvqa_single17_fixedgate_seed44_answer90_stop10_lr3e4_5ep"


def training_command(output):
    return ("pathvqa.train_visual_selection_prefix", "--dataset", "pathvqa",
            "--model-path", MODEL, "--data-root", PATH_DATA, "--output-dir", output,
            "--experiment-name", EXPERIMENT, "--model-seed", 44, "--wg-variant", "w3",
            "--visual-prompt-mode", "c_gate", "--single17", "--read-write-learning-rate", "3e-4",
            "--answer-90-10", "--epochs", 5, "--save-epochs", *EPOCHS,
            "--batch-size", 2, "--gradient-accumulation", 16, "--correct-loss-accumulation")


def require_success(parent):
    status = (parent / "exit_status.txt").read_text(encoding="utf-8").splitlines()
    current = (parent / "current").read_text(encoding="utf-8").strip()
    if "stage=completed" not in status or current != "completed" or (parent / "STOP").exists():
        raise RuntimeError("Parent queue failed or stopped")
    selections = json.loads((parent / "selection.json").read_text(encoding="utf-8"))
    if set(selections) != {name(*job) for job in JOBS}:
        raise RuntimeError("Parent queue selections incomplete")


def check_training(output):
    report = json.loads((output / "train_report.json").read_text(encoding="utf-8"))
    expected = dict(dataset="PathVQA", model_seed=44, data_seed=42, epochs=5,
                    saved_epochs=list(EPOCHS), total_trainable_parameters=1565315, single17=True,
                    visual_prompt_mode="c_gate", ablation_mode="c_gate", read_write_learning_rate=3e-4)
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"Unexpected {key}: {report[key]}")
    if report["loss_policy"]["answer_mean"] != .9 or report["loss_policy"]["im_end"] != .1:
        raise ValueError("Unexpected answer supervision")
    for epoch in EPOCHS:
        ck = output / f"checkpoints/epoch_{epoch}"
        cfg = json.loads((ck / "visual_selection_prefix_config.json").read_text(encoding="utf-8"))
        if (cfg["layers"] != [17] or cfg["ablation_mode"] != "c_gate" or cfg["wg_variant"] != "w3"
                or not cfg["single17"] or cfg["output_branches"] != 3):
            raise ValueError(f"Invalid checkpoint: {ck}")


def run(suite):
    output = suite / EXPERIMENT
    output.mkdir()
    run_step(suite, output, "train", *training_command(output))
    check_training(output)
    scores, paths = {}, {}
    for epoch in EPOCHS:
        ck = output / f"checkpoints/epoch_{epoch}"
        folder = folder_for(output, epoch)
        run_step(suite, output, f"eval_epoch_{epoch}", *eval_command("single17", ck, folder))
        scores[epoch] = correct("single17", ck, folder)
        paths[epoch] = str(folder)
        print(now(), EXPERIMENT, scores, flush=True)
    best = max(scores, key=lambda e: (scores[e], -e))
    result = dict(correct=scores, total=6259, selected_epoch=best, evaluations=paths,
                  selected_checkpoint=str(output / f"checkpoints/epoch_{best}"), finished=now())
    (output / "selection.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(now(), "selected", best, scores[best], flush=True)


def main():
    import fcntl

    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    parent = parser.parse_args().parent
    if (parent.parent.resolve() != ROOT.resolve() or not parent.name.startswith("revision_day19_")
            or not (parent / "config.txt").is_file()):
        raise ValueError("Expected a revision_day19 queue under WG")
    suite = ROOT / f"single17_fixedgate_after_{parent.name}"
    suite.mkdir()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (suite / "config.txt").write_text(
        f"parent={parent}\npid={os.getpid()}\ncommit={commit}\nshutdown=0\n", encoding="utf-8")
    status = "failed"
    try:
        (suite / "current").write_text("waiting_for_parent\n", encoding="utf-8")
        print(now(), suite, "waiting for", parent, flush=True)
        # The parent holds this lock through writing its final status. No GPU while waiting.
        with (ROOT / ".run.lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            require_success(parent)
            run(suite)
            (suite / "current").write_text("completed\n", encoding="utf-8")
            status = "completed"
    finally:
        (suite / "exit_status.txt").write_text(f"stage={status}\nfinished={now()}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
