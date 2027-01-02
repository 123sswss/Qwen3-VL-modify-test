"""Revision 19, 24/25 and partial 22. Single serial validation-only queue."""
import json
from pathlib import Path

from diagnostics import run_slake_en_main44 as slake
from diagnostics.run_pathvqa_cocoop_pair import EPOCHS, ROOT, evaluate_result, now, run_step
from diagnostics.run_slake_en_w3_lr import DATA, MODEL, check_training, run_queue

PATH_DATA = Path("/root/autodl-tmp/dataset/pathVQA")
PARAMS = dict(single17=1565699, triple17=1864963, c_qmap=1815811, c_gate=1864579)
JOBS = ([(method, seed) for seed in (45, 46) for method in ("w3", "r2", "h354")]
        + [(method, seed) for method in PARAMS for seed in (44, 45, 46)])
REUSE = {
    ("single17", 44): ROOT / "w3_controls_20261225_093520_427819/pathvqa_single17_seed44",
    ("triple17", 44): ROOT / "triple17_after_w3_controls_20261227_194118_538745",
    **{(m, 44): ROOT / "after_20261223_111249_3868_seed44" / m for m in ("c_qmap", "c_gate")},
    **{(m, seed): ROOT / parent / f"pathvqa_{m}_seed{seed}"
       for m, parent in (("c_qmap", "w3_controls_20261227_005957_507870"),
                         ("c_gate", "w3_controls_20261227_114524_525692")) for seed in (45, 46)},
}


def name(method, seed):
    if method in slake.NAMES:
        return slake.NAMES[method].replace("seed44", f"seed{seed}")
    return f"w3_pathvqa_{method}_seed{seed}_answer90_stop10_lr3e4_5ep"


def train_command(method, seed, output):
    if (method, seed) not in JOBS or (method, seed) in REUSE:
        raise ValueError(f"Unexpected training request: {method}, {seed}")
    if method in ("r2", "h354"):
        return slake.training_command(method, output, seed)
    opts = (("--dataset", "slake", "--data-root", DATA, "--slake-english", "--w3-h1-lr", "5e-4")
            if method == "w3" else ("--dataset", "pathvqa", "--data-root", PATH_DATA,
                                    f"--{method}", "--read-write-learning-rate", "3e-4"))
    return ("pathvqa.train_visual_selection_prefix", "--model-path", MODEL, *opts,
            "--output-dir", output, "--experiment-name", output.name, "--model-seed", seed,
            "--wg-variant", "w3", "--answer-90-10", "--epochs", 5, "--save-epochs", *EPOCHS,
            "--batch-size", 2, "--gradient-accumulation", 16, "--correct-loss-accumulation")


def check_source(method, seed, source):
    if method == "w3":
        check_training(source, "5e-4", seed)
    elif method in ("r2", "h354"):
        slake.check_baseline(method, source, seed)
    else:
        r = json.loads((source / "train_report.json").read_text(encoding="utf-8"))
        expected = dict(dataset="PathVQA", model_seed=seed, data_seed=42, epochs=5,
                        saved_epochs=list(EPOCHS), total_trainable_parameters=PARAMS[method],
                        read_write_learning_rate=3e-4,
                        visual_prompt_mode=method if method.startswith("c_") else "split18")
        if (any(r[key] != v for key, v in expected.items())
                or any(bool(r.get(m)) != (method == m) for m in ("single17", "triple17"))
                or r["loss_policy"]["answer_mean"] != 0.9 or r["loss_policy"]["im_end"] != 0.1):
            raise ValueError(f"Unexpected training protocol: {source}")
    weights = {"r2": "adapter_config.json", "h354": "cocoop_prompt.pt"}
    for epoch in EPOCHS:
        file = source / f"checkpoints/epoch_{epoch}" / weights.get(method, "visual_selection_prefix.pt")
        if file.stat().st_size == 0:
            raise ValueError(f"Empty checkpoint: {file}")


def eval_command(method, checkpoint, folder):
    if method in slake.BACKENDS:
        args = ("slake.slake_official_eval", "--backend", slake.BACKENDS[method],
                "--questions", DATA / "validation.json", "--image-root", DATA / "imgs",
                "--expected-split", "validation", "--language", "en")
    else:
        args = ("pathvqa.pathvqa_official_eval", "--backend", "visual-selection-prefix",
                "--data-root", PATH_DATA, "--split", "validation")
    return (*args, "--checkpoint", checkpoint, "--base-model", MODEL, "--no-instruction",
            "--temperature", 0, "--max-new-tokens", 32, "--answer-mode", "raw", "--output-dir", folder)


def correct(method, checkpoint, folder):
    if method in slake.BACKENDS:
        return slake.score(folder, checkpoint, slake.BACKENDS[method])
    accuracy = evaluate_result(folder, checkpoint, "visual-selection-prefix")
    rows = json.loads((folder / "pathvqa_comparisons.json").read_text(encoding="utf-8"))
    count = sum(int(row["correct"]) for row in rows)
    if (len(rows) != 6259 or len({r["question_id"] for r in rows}) != 6259
            or abs(count * 100 / 6259 - accuracy) > 0.000051):
        raise ValueError(f"Invalid question count or accuracy: {folder}")
    return count


def folder_for(output, epoch):
    return output / f"eval_validation_no_instruction/epoch_{epoch}"


def preflight():
    for (method, seed), source in REUSE.items():
        check_source(method, seed, source)
        score = correct(method, source / "checkpoints/epoch_5", folder_for(source, 5))
        print(now(), "reuse", method, seed, score, flush=True)


def run(suite):
    preflight()
    results = {}
    for method, seed in JOBS:
        output = suite / name(method, seed)
        output.mkdir()
        source = REUSE.get((method, seed), output)
        if source == output:
            run_step(suite, output, "train", *train_command(method, seed, output))
            check_source(method, seed, source)
        scores, paths = {}, {}
        for epoch in EPOCHS:
            checkpoint = source / f"checkpoints/epoch_{epoch}"
            reuse = source != output and epoch == 5
            folder = folder_for(source if reuse else output, epoch)
            if not reuse:
                run_step(suite, output, f"eval_epoch_{epoch}", *eval_command(method, checkpoint, folder))
            scores[epoch] = correct(method, checkpoint, folder)
            paths[epoch] = str(folder)
            print(now(), output.name, scores, flush=True)
        best = max(scores, key=lambda e: (scores[e], -e))
        result = dict(correct=scores, total=1053 if method in slake.BACKENDS else 6259,
                      selected_epoch=best, evaluations=paths, training=str(source),
                      selected_checkpoint=str(source / f"checkpoints/epoch_{best}"), finished=now())
        (output / "selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        results[output.name] = result
        tmp = suite / "selection.tmp"
        tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(suite / "selection.json")
        print(now(), output.name, "selected", best, scores[best], flush=True)


if __name__ == "__main__":
    run_queue("revision_day19", [name(*job) for job in JOBS], run)
