"""Frozen V1 / C1 / D1 / D2 readout interventions on PathVQA Validation."""
import argparse
import hashlib
import itertools
import json
import subprocess
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from pathvqa.pathvqa_vqa_metric import normalize_pathvqa_answer as normalize


ROOT = Path("pathvqa/outputs/阶段一")
RUNS = {
    "v1": ROOT / "pathvqa_v1_answer90_stop10_lr3e4_5ep_seed44_20261215_123545_7629",
    "c1": ROOT / "C1/pathvqa_v1_c1_cosine_qk_answer90_stop10_lr3e4_5ep_seed44_20261217_100333_1415",
    "d1": ROOT / "D/20261217_162406_11245/d1",
    "d2": ROOT / "D/20261217_162406_11245/d2",
}
LAYERS = (5, 11, 17)
MODES = ("normal", "global", "residual", "double")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def bind(name):
    run = ROOT/"E/20261218_152917_11376/e4b" if name == "e4b" else RUNS[name]
    ck = run / "checkpoints/epoch_5"
    ev = run / "eval_validation/epoch_5"
    report = read(run / "train_report.json")
    cfg = read(ck / "visual_selection_prefix_config.json")
    summary = read(ev / "pathvqa_summary.json")
    method = "visual_selection_prefix_p20_v1" + dict(v1="", c1="_cosine_qk", d1="_d1", d2="_d2", e4b="_e4b")[name]
    check(cfg["method"] == report["method"] == method and tuple(cfg["layers"]) == LAYERS
          and report["model_seed"] == cfg["init_seed"] == 44 and report["data_seed"] == 42
          and report["epochs"] == 5 and report["loss_policy"]["answer_mean"] == .9, str(run))
    check(Path(summary["checkpoint"]).resolve() == ck.resolve() and summary["count"] == 6259
          and summary["split"] == "validation" and summary["instruction"] == "short-answer"
          and summary["max_new_tokens"] == 32 and summary["temperature"] == 0
          and summary["answer_mode"] == "raw", str(ev))
    refs = ev / "pathvqa_comparisons.json"
    return dict(checkpoint=str(ck), model=summary["base_model"], method=method,
                weights=sha(ck / "visual_selection_prefix.pt"), config=sha(ck / "visual_selection_prefix_config.json"),
                archive=sha(refs), comparisons=str(refs), commit=report["git_commit"])


@contextmanager
def intervention(model, mode):
    """Only the pre-LN summaries change. The backbone and the gate are untouched."""
    state = {}
    handles = []
    def hook(layer):
        def replace(_module, args):
            z, = args
            check(z.shape == (1, 2560) and layer not in state, "expected one image and one prefill")
            if "g" not in state:
                state["g"] = model._features["value"].float().mean(0, keepdim=True)
            g = state["g"]
            state[layer] = z
            if mode == "normal":
                return None
            if mode == "global":
                return (g,)
            return (z - g if mode == "residual" else 2*z - g,)
        return replace
    check(model.diagnostic_probe is None and len(model.value_norms) == 3, "unexpected probe")
    model.diagnostic_probe = {}
    try:
        for layer, norm in zip(LAYERS, model.value_norms):
            handles.append(norm.register_forward_pre_hook(hook(layer)))
        yield state
        state["shift"] = model.diagnostic_probe["shift"].flatten()
        state["gate"] = model.diagnostic_probe["layer_weights"].flatten()
        state["z"] = torch.cat([state[i] for i in LAYERS]).float().cpu()
        state["g"] = state["g"].flatten().cpu()
    finally:
        for handle in handles:
            handle.remove()
        model.diagnostic_probe = None


def cosine(a, b):
    denom = float(a.norm()*b.norm())
    return float(a.dot(b))/denom if denom > 1e-12 else None


def inspect_one(interface, image, entry):
    from pathvqa.pathvqa_official_eval import build_prompt, extract_generated_answer
    question = entry["question"]
    row = {k: entry[k] for k in ("question_id", "image_id", "question", "reference", "question_type")}
    row["archived"] = entry["prediction"]
    stats = row["stats"] = {}
    for mode in MODES:
        with intervention(interface.model, mode) as state:
            raw = interface.infer(image, build_prompt(question, None), max_new_tokens=32,
                                  temperature=0, question=question)
        answer = normalize(extract_generated_answer(raw, "raw"))
        row[mode] = dict(raw=raw, prediction=answer, correct=answer == entry["reference"])
        shift = state["shift"]
        stats[mode+"_norm"] = float(shift.norm())
        if mode == "normal":
            base = state
            z, g = state["z"], state["g"]
            r = z - g
            stats["global_value_norm"] = float(g.norm())
            for i, layer in enumerate(LAYERS):
                stats[f"rho{layer}"] = float(r[i].norm()/g.norm().clamp_min(1e-8))
                stats[f"gate{layer}"] = float(state["gate"][i])
            for i,j in itertools.combinations(range(3), 2):
                for tag, vectors in (("raw", z), ("centered", r)):
                    stats[f"{tag}_{LAYERS[i]}_{LAYERS[j]}"] = cosine(vectors[i], vectors[j])
        else:
            for key in ("g", "z", "gate"):
                torch.testing.assert_close(state[key], base[key], rtol=1e-4, atol=1e-5)
            ref = base["shift"]
            stats[mode+"_shift_cos"] = cosine(shift, ref)
            stats[mode+"_shift_delta"] = float((shift-ref).norm()/ref.norm().clamp_min(1e-8))
    return row, z, r


def pairs(records):
    out = []
    for (a,z,r),(b,y,s) in itertools.combinations(records, 2):
        if normalize(a["question"]) == normalize(b["question"]):
            continue
        values = {}
        for i, layer in enumerate(LAYERS):
            values[f"raw{layer}"] = cosine(z[i], y[i])
            values[f"centered{layer}"] = cosine(r[i], s[i])
        out.append(dict(ids=[a["question_id"], b["question_id"]], stats=values))
    return out


def medians(rows):
    if not rows:
        return {}
    result = {}
    for key in rows[0]["stats"]:
        vals = [r["stats"][key] for r in rows if r["stats"][key] is not None]
        result[key] = float(np.median(vals)) if vals else None
    return result


def summarize(groups):
    rows = [r for group in groups for r in group["rows"]]
    paired = [p for group in groups for p in group["pairs"]]
    result = dict(images=len(groups), questions=len(rows), pairs=len(paired), pair_medians=medians(paired),
                  archive_mismatches=sum(r["normal"]["prediction"] != r["archived"] for r in rows))
    by = defaultdict(list)
    for row in rows:
        by["overall"].append(row)
        by[row["question_type"]].append(row)
        if row["question_type"] != "yes/no":
            by["free-form"].append(row)
    for name, part in by.items():
        result[name] = dict(n=len(part), medians=medians(part),
                            accuracy={m: 100*sum(r[m]["correct"] for r in part)/len(part) for m in MODES})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=[*RUNS, "check"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    binding = dict(runs={name: bind(name) for name in RUNS}, modes=list(MODES),
                   commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    meta = out / "binding.json"
    if meta.exists():
        check(binding == read(meta), "binding changed, use a new output directory")
    elif args.name == "check":
        out.mkdir(parents=True, exist_ok=True)
        save(meta, binding)
    else:
        raise RuntimeError("run check first")
    if args.name == "check":
        print("[BOUND]", list(RUNS))
        return
    from pathvqa.data_pipeline import PathVQAParquetStore
    from pathvqa.pathvqa_official_eval import image_fingerprint
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    info = binding["runs"][args.name]
    folder = out / args.name
    folder.mkdir(exist_ok=True)
    store = PathVQAParquetStore("/root/autodl-tmp/dataset/pathVQA", "validation")
    entries = read(Path(info["comparisons"]))
    check(len(entries) == len(store.samples) == 6259, "expected full Validation")
    images = defaultdict(list)
    for record, entry in zip(store.samples, entries):
        check(record["question_id"] == entry["question_id"] and record["question"] == entry["question"]
              and normalize(record["answer"]) == entry["reference"], "archive metadata mismatch")
        images[entry["image_id"]].append((record, entry))
    check(len(images) == 832, "image count mismatch")
    interface = None
    done = []
    n = 0
    start = time.monotonic()
    for i, (image_id, batch) in enumerate(images.items(), 1):
        path = folder / (image_id+".json")
        check(len(image_id)==64 and all(c in "0123456789abcdef" for c in image_id), "bad fingerprint")
        if not path.exists():
            if interface is None:
                interface = VisualSelectionPrefixInterface(info["checkpoint"], info["model"])
            group = []
            for record, entry in batch:
                image = store.load_image(record)
                try:
                    check(image_fingerprint(image)==image_id, "image mismatch")
                    group.append(inspect_one(interface, image, entry))
                finally:
                    image.close()
            save(path, dict(rows=[item[0] for item in group], pairs=pairs(group)))
        chunk = read(path)
        check([r["question_id"] for r in chunk["rows"]] == [e["question_id"] for _,e in batch], "resume mismatch")
        done.append(chunk)
        n += len(batch)
        if i == 1 or i % 10 == 0:
            print(f"[{args.name}] images={i}/832 questions={n}/6259 elapsed={time.monotonic()-start:.0f}s")
    check(bind(args.name) == info, "checkpoint or reference changed")
    result = summarize(done)
    save(folder/"summary.json", result)
    print("[DONE]", args.name, result["overall"]["accuracy"], "archive_mismatches", result["archive_mismatches"])


if __name__ == "__main__":
    main()
