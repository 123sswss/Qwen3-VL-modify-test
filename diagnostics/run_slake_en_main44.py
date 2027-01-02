"""Revision 18. SLAKE-English seed44, raw questions, validation only."""
import json

from diagnostics.run_pathvqa_cocoop_pair import EPOCHS, ROOT, now, run_step
from diagnostics.run_slake_en_w3_lr import DATA, MODEL, check_training, read_correct, run_queue


W3 = "w3_slake_en_p20_seed44_answer90_stop10_lr5e-4_5ep"
SOURCE = ROOT / "slake_en_w3_lr_20270101_132312_733119" / W3
REUSED = ROOT / "slake_en_w3_no_instruction_20270101_182310_742442" / W3 / "eval_validation_no_instruction/epoch_5"
BACKENDS = {"w3": "visual-selection-prefix", "r2": "lora", "h354": "cocoop-style"}
NAMES = {"w3": W3, "r2": "slake_en_lora_full_model_attention_r2_native_5ep_seed44",
         "h354": "slake_en_cocoop_style_p20_h354_native_5ep_seed44"}


def training_command(method, output, seed=44):
    common = ("--dataset", "slake", "--slake-english", "--model-path", MODEL, "--data-root", DATA,
              "--output-dir", output, "--experiment-name", output.name, "--seed", seed, "--data-seed", 42,
              "--epochs", 5, "--correct-loss-accumulation")
    if method == "r2":
        return ("pathvqa.train_visual_lora", *common, "--target-scope", "full_model",
                "--last-n-vision-layers", 24, "--rank", 2, "--expected-trainable-parameters", 1769472,
                "--save-epochs", *EPOCHS, "--batch-size", 1, "--gradient-accumulation", 32,
                "--learning-rate", "1e-4")
    if method == "h354":
        return ("pathvqa.train_cocoop", *common, "--prompt-length", 20, "--bottleneck-dim", 354,
                "--expected-trainable-parameters", 1866594, "--batch-size", 2, "--gradient-accumulation", 16,
                "--prompt-learning-rate", 0.3, "--meta-net-learning-rate", "3e-4")
    raise ValueError(method)


def check_baseline(method, output, seed=44):
    report = json.loads((output / "train_report.json").read_text(encoding="utf-8"))
    expected = dict(languages="en", seed=seed, data_seed=42, epochs=5,
                    loss_accumulation_protocol="equal_microbatch_mean_trainer_normalized")
    if method == "r2":
        expected.update(dataset="slake", dataset_samples=4918, rank=2, target_scope="full_model_attention",
                        learning_rate=1e-4, effective_batch_size=32, predicted_trainable_parameters=1769472)
    else:
        expected.update(dataset="SLAKE", train_samples=4918, prompt_length=20, bottleneck_dim=354,
                        prompt_learning_rate=0.3, meta_net_learning_rate=3e-4, trainable_parameters=1866594,
                        batch_size=2, gradient_accumulation=16, answer_supervision="dataset_native_answer")
    for key, value in expected.items():
        if report[key] != value:
            raise ValueError(f"{method}: unexpected {key}={report[key]}")
    if not set(EPOCHS).issubset(report["saved_epochs"]):
        raise ValueError(f"Missing checkpoints for {method}")


def score(folder, checkpoint, backend):
    value = read_correct(folder, checkpoint, backend=backend, instruction=None)
    timing = json.loads((folder / "slake_summary.json").read_text(encoding="utf-8"))["timing"]
    if timing["successful_requests"] != 1053:
        raise ValueError(f"Incomplete validation: {folder}")
    return value


def preflight():
    check_training(SOURCE, "5e-4")
    for epoch in EPOCHS:
        path = SOURCE / f"checkpoints/epoch_{epoch}/visual_selection_prefix.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
    value = score(REUSED, SOURCE / "checkpoints/epoch_5", BACKENDS["w3"])
    if value != 863:
        raise ValueError("Unexpected W3 reference score")
    return value


def run(suite):
    fifth = preflight()
    for method, backend in BACKENDS.items():
        output = suite / NAMES[method]
        output.mkdir()
        source = SOURCE if method == "w3" else output
        if method != "w3":
            run_step(suite, output, "train", *training_command(method, output))
            check_baseline(method, output)
        scores, paths = {}, {}
        for epoch in EPOCHS:
            checkpoint = source / f"checkpoints/epoch_{epoch}"
            if method == "w3" and epoch == 5:
                folder, scores[epoch] = REUSED, fifth
            else:
                folder = output / f"eval_validation_no_instruction/epoch_{epoch}"
                run_step(suite, output, f"eval_epoch_{epoch}", "slake.slake_official_eval",
                         "--backend", backend, "--base-model", MODEL, "--checkpoint", checkpoint,
                         "--questions", DATA / "validation.json", "--image-root", DATA / "imgs",
                         "--expected-split", "validation", "--language", "en", "--no-instruction",
                         "--temperature", 0, "--max-new-tokens", 32, "--answer-mode", "raw",
                         "--output-dir", folder)
                scores[epoch] = score(folder, checkpoint, backend)
            paths[epoch] = str(folder)
            print(now(), method, scores, flush=True)
        best = max(scores, key=lambda epoch: (scores[epoch], -epoch))
        result = dict(correct=scores, total=1053, selected_epoch=best, evaluations=paths,
                      training=str(source), selected_checkpoint=str(source / f"checkpoints/epoch_{best}"),
                      finished=now())
        (output / "selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(now(), method, "selected", best, flush=True)


if __name__ == "__main__":
    run_queue("slake_en_main44", BACKENDS, run)
