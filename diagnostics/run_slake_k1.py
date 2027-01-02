"""Run one native-supervision control inside a running day19 queue's GPU slot."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from diagnostics import run_revision_day19 as q
from diagnostics.eval_barrier import lock_path

EXPERIMENT = "k1_w3_slake_en_p20_seed44_native_lr5e-4_5ep"
AFTER = q.name("single17", 46)
BEFORE = q.name("triple17", 44)


def training_command(output):
    return ("pathvqa.train_visual_selection_prefix", "--model-path", q.MODEL,
            "--dataset", "slake", "--data-root", q.DATA, "--slake-english",
            "--w3-h1-lr", "5e-4", "--output-dir", output, "--experiment-name", EXPERIMENT,
            "--model-seed", 44, "--wg-variant", "w3", "--w3-native-supervision",
            "--epochs", 5, "--save-epochs", *q.EPOCHS, "--batch-size", 2,
            "--gradient-accumulation", 16, "--correct-loss-accumulation")


def run(suite, parent):
    output = suite / EXPERIMENT
    output.mkdir()
    q.run_step(suite, output, "train", *training_command(output))
    q.check_source("w3", 44, output)
    report = json.loads((output / "train_report.json").read_text(encoding="utf-8"))
    if report["loss_policy"] != "native_token_mean" or report["optimizer"]["effective_batch_size"] != 32:
        raise ValueError("Unexpected K1 loss or batch size")
    scores, paths = {}, {}
    for epoch in q.EPOCHS:
        if (parent / "STOP").exists():
            raise RuntimeError("Parent STOP requested")
        ck = output / f"checkpoints/epoch_{epoch}"
        folder = q.folder_for(output, epoch)
        q.run_step(suite, output, f"eval_epoch_{epoch}", *q.eval_command("w3", ck, folder))
        scores[epoch] = q.correct("w3", ck, folder)
        paths[epoch] = str(folder)
        print(q.now(), EXPERIMENT, scores, flush=True)
    best = max(scores, key=lambda e: (scores[e], -e))
    result = dict(correct=scores, total=1053, selected_epoch=best, evaluations=paths,
                  training=str(output), selected_checkpoint=str(output / f"checkpoints/epoch_{best}"),
                  finished=q.now())
    (output / "selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(q.now(), "selected", best, scores[best], flush=True)


def check_parent(parent, pid):
    os.kill(pid, 0)
    if (parent / "STOP").exists() or (parent / "exit_status.txt").exists():
        raise RuntimeError("Parent stopped or exited")


def insert(parent, suite, pid):
    import fcntl

    check_parent(parent, pid)
    if not (parent / "current").read_text(encoding="utf-8").startswith(AFTER + "/"):
        raise RuntimeError("Expected Single17 seed46 to be in progress")
    path = lock_path(q.folder_for(parent / BEFORE, 3))
    path.parent.mkdir(parents=True, exist_ok=True)
    ready = path.with_suffix(".ready")
    with path.open("x", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if ready.exists() or (parent / BEFORE).exists():
            raise RuntimeError("Missed or stale insertion point")
        (suite / "current").write_text("waiting_for_single17_seed46\n", encoding="utf-8")
        print(q.now(), "armed", path, flush=True)
        while not ready.exists() or not ready.stat().st_size:
            check_parent(parent, pid)
            if (suite / "STOP").exists():
                raise RuntimeError("K1 STOP requested")
            time.sleep(2)
        check_parent(parent, pid)
        selected = json.loads((parent / "selection.json").read_text(encoding="utf-8"))
        current = (parent / "current").read_text(encoding="utf-8").strip()
        if (ready.read_text(encoding="utf-8") != str(pid) or current != BEFORE + "/eval_epoch_3"
                or set(selected[AFTER]["correct"]) != {"3", "4", "5"} or BEFORE in selected):
            raise RuntimeError("Unexpected queue state at handoff")
        print(q.now(), "Single17 selected", selected[AFTER]["selected_epoch"], flush=True)
        run(suite, parent)
        # Closing the exclusive lock resumes the original evaluator even on error.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    parent = parser.parse_args().parent
    if parent.parent.resolve() != q.ROOT.resolve() or not parent.name.startswith("revision_day19_"):
        raise ValueError("Expected a day19 suite")
    cfg = dict(line.split("=", 1) for line in (parent / "config.txt").read_text(encoding="utf-8").splitlines())
    if cfg["order"].split(",") != [q.name(*job) for job in q.JOBS] or cfg["shutdown"] != "0":
        raise ValueError("Queue configuration mismatch")
    suite = q.ROOT / ("k1_after_single17_" + parent.name)
    suite.mkdir()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    (suite / "config.txt").write_text(
        f"pid={os.getpid()}\nparent={parent}\ncommit={commit}\nafter={AFTER}\nbefore={BEFORE}\nshutdown=0\n",
        encoding="utf-8")
    status = "failed"
    try:
        insert(parent, suite, int(cfg["pid"]))
        status = "completed"
    finally:
        (suite / "current").write_text(status + "\n", encoding="utf-8")
        (suite / "exit_status.txt").write_text(f"stage={status}\nfinished={q.now()}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
