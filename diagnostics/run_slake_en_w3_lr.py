"""Revision 17: compare four W3 read/write rates on SLAKE English validation."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess

from diagnostics.run_pathvqa_cocoop_pair import ROOT, now, run_step


DATA = Path("/root/autodl-tmp/dataset/slake")
MODEL = Path("/root/autodl-tmp/model")
RATES = ("1e-4", "2e-4", "3e-4", "5e-4")


def check_training(output, rate, seed=44):
    report = json.loads((output / "train_report.json").read_text(encoding="utf-8"))
    expected = dict(dataset="SLAKE", languages="en", training_examples=4918, train_split="train",
                    model_seed=seed, data_seed=42, epochs=5, saved_epochs=[3, 4, 5],
                    visual_prompt_mode="split18", total_trainable_parameters=1864963,
                    read_write_learning_rate=float(rate))
    groups = report["optimizer"]["group_learning_rates"]
    if any(report[k] != v for k, v in expected.items()) or any(
        groups[k] != float(rate) for k in ("value_projection", "prefix_output")
    ):
        raise ValueError(f"Unexpected SLAKE W3 training configuration: {output}")


def read_correct(folder, checkpoint, *, backend="visual-selection-prefix",
                 instruction="language-aware-short-answer"):
    summary = json.loads((folder / "slake_summary.json").read_text(encoding="utf-8"))
    expected = dict(backend=backend, language="en", expected_split="validation",
                    total=1053, missing_predictions=0, extra_predictions=0, partial_evaluation=False,
                    instruction=instruction, max_new_tokens=32, temperature=0,
                    answer_mode="raw", metric="slake_vqa_normalized_exact_match")
    if (any(summary[k] != v for k, v in expected.items())
            or Path(summary["checkpoint"]).resolve() != checkpoint.resolve()
            or Path(summary["questions"]).resolve() != (DATA / "validation.json").resolve()
            or not 0 <= summary["correct"] <= 1053):
        raise ValueError(f"Unexpected SLAKE evaluation: {folder}")
    return summary["correct"]


def sweep(suite):
    scores = {}
    for rate in RATES:
        name = f"w3_slake_en_p20_seed44_answer90_stop10_lr{rate}_5ep"
        output = suite / name
        output.mkdir()
        run_step(suite, output, "train", "pathvqa.train_visual_selection_prefix",
                 "--model-path", MODEL, "--dataset", "slake", "--data-root", DATA,
                 "--output-dir", output, "--experiment-name", name,
                 "--slake-english", "--wg-variant", "w3", "--w3-h1-lr", rate,
                 "--answer-90-10", "--model-seed", 44, "--epochs", 5, "--save-epochs", 3, 4, 5,
                 "--batch-size", 2, "--gradient-accumulation", 16, "--correct-loss-accumulation")
        check_training(output, rate)
        checkpoint = output / "checkpoints/epoch_5"
        folder = output / "eval_validation/epoch_5"
        run_step(suite, output, "eval_epoch_5", "slake.slake_official_eval",
                 "--backend", "visual-selection-prefix", "--base-model", MODEL,
                 "--checkpoint", checkpoint, "--questions", DATA / "validation.json",
                 "--image-root", DATA / "imgs", "--expected-split", "validation", "--language", "en",
                 "--temperature", 0, "--max-new-tokens", 32, "--answer-mode", "raw", "--output-dir", folder)
        scores[rate] = read_correct(folder, checkpoint)
        print(now(), rate, scores[rate], "/1053", flush=True)
        (output / "exit_status.txt").write_text(f"stage=completed\nfinished={now()}\n", encoding="utf-8")
    # Prefer the reference rate on ties, then the first tied candidate in sweep order.
    best = max(RATES, key=lambda rate: (scores[rate], rate == "3e-4"))
    result = dict(epoch=5, total=1053, correct=scores, selected_rate=best)
    (suite / "selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(now(), result, flush=True)


def run_queue(prefix, order, task):
    import fcntl

    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".run.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        suite = ROOT / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
        suite.mkdir()
        print(now(), suite, flush=True)
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        (suite / "config.txt").write_text(
            f"pid={os.getpid()}\ncommit={commit}\norder={','.join(order)}\nshutdown=0\n", encoding="utf-8")
        status = "failed"
        try:
            task(suite)
            (suite / "current").write_text("completed\n", encoding="utf-8")
            status = "completed"
        finally:
            (suite / "exit_status.txt").write_text(
                f"stage={status}\nfinished={now()}\n", encoding="utf-8")


def main():
    run_queue("slake_en_w3_lr", RATES, sweep)


if __name__ == "__main__":
    main()
