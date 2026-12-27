"""CPU-only paired comparison for the W3 gate4 suite. Run from repo root."""
import argparse
import json
from pathlib import Path

import numpy as np


SEEDS = (44, 45, 46)
METHODS = {"w3": "p20_v1", "c_qmap": "c_qmap", "c_image_only": "c_image_only"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def runs(suite, cgate=None):
    root = suite.parent
    for mode in METHODS:
        for seed in SEEDS:
            if mode == "w3":
                p = root / ("20261221_115122_7160/w3" if seed == 44 else
                            f"20261223_111249_3868/w3_90_seed{seed}")
            elif seed == 44:
                p = root / "after_20261223_111249_3868_seed44" / mode
            else:
                p = suite / f"pathvqa_{mode}_seed{seed}"
            yield mode, seed, p
    if cgate is not None:
        yield "c_gate", 44, root / "after_20261223_111249_3868_seed44/c_gate"
        for seed in SEEDS[1:]:
            yield "c_gate", seed, cgate / f"pathvqa_c_gate_seed{seed}"


def load(mode, seed, p):
    t = read(p / "train_report.json")
    ev = p / "eval_validation_no_instruction/epoch_5"
    s = read(ev / "pathvqa_summary.json")
    rows = read(ev / "pathvqa_comparisons.json")
    method = "c_gate" if mode == "c_gate" else METHODS[mode]
    if not (t["method"] == f"visual_selection_prefix_{method}_w3"
            and (t["model_seed"], t["data_seed"], t["epochs"]) == (seed, 42, 5)
            and t["read_write_learning_rate"] == 3e-4
            and t["loss_policy"] == dict(answer_mean=.9, im_end=.1, template_newlines=0,
                                         reduction="mean_per_example")
            and Path(s["checkpoint"]).resolve() == (p / "checkpoints/epoch_5").resolve()
            and s["instruction"] is None and s["temperature"] == 0 and s["max_new_tokens"] == 32
            and s["split"] == "validation" and s["answer_mode"] == "raw"
            and len(rows) == s["count"] == 6259 and len({r["question_id"] for r in rows}) == 6259
            and round(100 * sum(r["correct"] for r in rows) / len(rows), 4) == s["overall_accuracy"]):
        raise ValueError(f"protocol mismatch: {p}")
    return rows


def paired_ci(delta, images):
    inv = np.unique(images, return_inverse=True)[1]
    sizes = np.bincount(inv)
    sums = np.bincount(inv, weights=delta)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(20):
        ix = rng.integers(len(sizes), size=(250, len(sizes)))
        draws.extend(100 * sums[ix].sum(1) / sizes[ix].sum(1))
    return np.percentile(draws, [2.5, 97.5]).round(5).tolist()


def describe(scores, images):
    out = {"count": len(images), "images": len(set(images)), "models": {}, "pairs": {}}
    for name, a in scores.items():
        acc = 100 * a.mean(1)
        out["models"][name] = dict(correct=a.sum(1).tolist(), accuracy=acc.tolist(),
                                   mean=float(acc.mean()), sample_sd=float(acc.std(ddof=1)))
    pairs = [("w3", "c_qmap"), ("c_qmap", "c_image_only"), ("w3", "c_image_only")]
    if "c_gate" in scores:
        pairs.extend([("w3", "c_gate"), ("c_gate", "c_image_only")])
        d = (scores["w3"] - scores["c_qmap"]) - (scores["c_gate"] - scores["c_image_only"])
        out["query_gate_interaction"] = dict(
            pp=(100 * d.mean(1)).tolist(), mean_pp=float(100 * d.mean()),
            fixed_seed_mean_image_ci95=paired_ci(d.mean(0), images))
    for x, y in pairs:
        d = scores[x] - scores[y]
        out["pairs"][x + "_minus_" + y] = dict(
            gains=(d > 0).sum(1).tolist(), losses=(d < 0).sum(1).tolist(),
            pp=(100 * d.mean(1)).tolist(), mean_pp=float(100 * d.mean()),
            fixed_seed_mean_image_ci95=paired_ci(d.mean(0), images))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", type=Path)
    ap.add_argument("--cgate", type=Path)
    ap.add_argument("--check-archives", action="store_true")
    args = ap.parse_args()
    scores = {mode: [] for mode in METHODS}
    if args.cgate:
        scores["c_gate"] = []
    keys = ("question_id", "image_id", "question", "reference", "answer_type", "question_type")
    reference = None
    paths = []
    for mode, seed, p in runs(args.suite, args.cgate):
        if args.check_archives and mode != "w3" and seed != 44:
            continue
        rows = load(mode, seed, p)
        identity = [tuple(r[k] for k in keys) for r in rows]
        if reference is None:
            reference = identity
        if identity != reference:
            raise ValueError(f"unpaired questions: {p}")
        paths.append(str(p))
        scores[mode].append([int(r["correct"]) for r in rows])
    print("Verified", len(paths), "runs")
    if args.check_archives:
        return
    images = np.array([r[1] for r in reference])
    groups = {"overall": np.ones(len(images), bool)}
    for kind in ("yes/no", "free-form", "what", "where"):
        groups[kind] = np.array([kind in r[4:] for r in reference])
    result = dict(seeds=SEEDS, paths=paths, bootstrap="5000 image draws, seed 42, fixed runs",
                  groups={k: describe({m: np.array(v)[:, mask] for m, v in scores.items()},
                                      images[mask]) for k, mask in groups.items()})
    output = args.cgate / "paired_factorial.json" if args.cgate else args.suite / "paired_gate4.json"
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result["groups"]["overall"]))


if __name__ == "__main__":
    main()
