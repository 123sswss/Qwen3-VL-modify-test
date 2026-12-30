"""Validate reused PathVQA checkpoints and select epochs within the overnight run."""
import argparse
import json
from pathlib import Path

OUTPUTS = Path("pathvqa/outputs")
WG = OUTPUTS / "阶段一/WG"
LORA = OUTPUTS / "lora/pathvqa_lora_full_model_attention_r2_norm_fixed_5ep_b1a32_seed44_20261001_1"
LORA_EVAL = OUTPUTS / "qdpt7_baselines_no_instruction_seed44_20261215/lora_r2"


def sources(suite):
    return {
        "select_p30": {
            44: WG / "w3_controls_20261229_201543_621108/pathvqa_h2_p30_seed44",
            45: suite / "pathvqa_h2_p30_seed45",
            46: suite / "pathvqa_h2_p30_seed46",
        },
        "select_p20": {
            44: WG / "20261221_115122_7160/w3",
            45: WG / "20261223_111249_3868/w3_90_seed45",
            46: WG / "20261223_111249_3868/w3_90_seed46",
        },
        "select_lora_r2": {44: LORA},
    }


def score(folder, source, epoch):
    path = folder / "pathvqa_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    expected = dict(count=6259, split="validation", instruction=None, answer_mode="raw",
                    temperature=0, max_new_tokens=32, partial_evaluation=False,
                    backend="lora" if source == LORA else "visual-selection-prefix")
    for key, value in expected.items():
        if summary[key] != value:
            raise ValueError(f"{path}: {key}={summary[key]!r}, expected {value!r}")
    checkpoint = source / f"checkpoints/epoch_{epoch}"
    if Path(summary["checkpoint"]).resolve() != checkpoint.resolve():
        raise ValueError(f"Wrong checkpoint for {path}")
    accuracy = summary["overall_accuracy"]
    if summary["timing"]["successful_requests"] != 6259 or not 0 <= accuracy <= 100:
        raise ValueError(f"Incomplete results: {path}")
    return accuracy


def fifth(source):
    return LORA_EVAL if source == LORA else source / "eval_validation_no_instruction/epoch_5"


def preflight(suite):
    for mode, runs in sources(suite).items():
        lines = []
        for seed, source in runs.items():
            backend = "lora" if source == LORA else "visual-selection-prefix"
            lines.append(f"{seed}\t{backend}\t{source.as_posix()}\n")
            if source.parent == suite:  # generated in groups 1 and 2
                continue
            report = json.loads((source / "train_report.json").read_text(encoding="utf-8"))
            if (report.get("model_seed", report.get("seed")), report["data_seed"], report["epochs"]) != (seed, 42, 5):
                raise ValueError(f"Wrong training run: {source}")
            files = (("adapter_model.safetensors", "adapter_config.json") if source == LORA
                     else ("visual_selection_prefix.pt", "visual_selection_prefix_config.json"))
            for epoch in (3, 4):
                for name in files:
                    path = source / f"checkpoints/epoch_{epoch}" / name
                    if path.stat().st_size == 0:
                        raise ValueError(f"Empty checkpoint file: {path}")
            print("[REUSE]", source, score(fifth(source), source, 5))
        (suite / f"{mode}.tsv").write_bytes("".join(lines).encode("utf-8"))


def select(suite, mode):
    results = {}
    for seed, source in sources(suite)[mode].items():
        scores = {e: score(suite / mode / f"seed{seed}/epoch_{e}", source, e) for e in (3, 4)}
        scores[5] = score(fifth(source), source, 5)
        # A single correct answer is ~0.016 pp, well above the 4-decimal score precision.
        best = max(scores, key=lambda e: (scores[e], -e))
        results[seed] = dict(source=str(source), validation=scores, selected_epoch=best)
        print("[SELECTED]", mode, seed, scores, best)
    (suite / mode / "selection.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", type=Path)
    parser.add_argument("mode", choices=["preflight", "select_p30", "select_p20", "select_lora_r2"])
    args = parser.parse_args()
    if args.mode == "preflight":
        preflight(args.suite)
    else:
        select(args.suite, args.mode)
