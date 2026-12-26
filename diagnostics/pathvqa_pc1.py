"""Frozen PathVQA question-summary interventions. No changes to native inputs."""
import argparse
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from diagnostics.pathvqa_question_audit import OUT as PAIRS, sample
from diagnostics.pathvqa_value_audit import ROOT, check, read, save, sha, normalize

WG = ROOT / "WG"
READ = WG / "w3_read_20261226_120915_483577"
RUNS = {"c_qmap": WG / "after_20261223_111249_3868_seed44/c_qmap",
        "r1": READ / "r1", "r2": READ / "r2"}
MODES = ("normal", "pc1", "residual", "mean")


def bind(name):
    run = RUNS[name]
    ck = run / "checkpoints/epoch_5"
    ev = run / "eval_validation_no_instruction/epoch_5"
    cfg = ck / "visual_selection_prefix_config.json"
    refs = ev / "pathvqa_comparisons.json"
    c, t, s = read(cfg), read(run/"train_report.json"), read(ev/"pathvqa_summary.json")
    expected = f"visual_selection_prefix_{name}_w3"
    check(c["method"] == t["method"] == expected and c["wg_variant"] == "w3"
          and c["ablation_mode"] == name and t["epochs"] == 5 and t["data_seed"] == 42
          and c["init_seed"] == t["model_seed"] == 44 and t["loss_policy"]["answer_mean"] == .9, str(ck))
    check(Path(s["checkpoint"]).resolve() == ck.resolve() and s["count"] == 6259
          and s["split"] == "validation" and s["instruction"] is None and s["max_new_tokens"] == 32
          and s["temperature"] == 0 and s["answer_mode"] == "raw", str(ev))
    return dict(checkpoint=str(ck), model=s["base_model"], comparisons=str(refs), archive=sha(refs),
                weights=sha(ck/"visual_selection_prefix.pt"), config=sha(cfg), method=expected)


def inputs(name):
    from pathvqa.data_pipeline import PathVQAParquetStore
    info = bind(name)
    entries = read(Path(info["comparisons"]))
    batches = read(PAIRS/"binding.json")["batches"]
    check(len(entries) == 6259 and len(batches) == 96 and sum(map(len, batches.values())) == 673, "size")
    check({k: list(map(list, v)) for k,v in sample(entries).items()} == batches, "fixed sample")
    store = PathVQAParquetStore("/root/autodl-tmp/dataset/pathVQA", "validation")
    for e, row in zip(entries, store.samples, strict=True):
        check(e["question_id"] == row["question_id"] and e["question"] == row["question"]
              and e["reference"] == normalize(row["answer"]), "entry mismatch")
    return info, entries, batches, store


def fit(u):
    x = u.cpu().double()
    mu = x.mean(0)
    x = x - mu
    values, vectors = torch.linalg.eigh(x.T @ x)
    ratio = float(values[-1] / values.sum())
    check(0 < ratio <= 1.0000001, "degenerate PCA")
    return mu.float(), vectors[:, -1].float(), ratio


def project(u, mu, axis, mode):
    if mode == "normal":
        return u
    if mode == "mean":
        return mu.expand_as(u)
    part = ((u - mu) @ axis).unsqueeze(-1) * axis
    if mode == "pc1":
        return mu + part
    if mode == "residual":
        return u - part
    raise ValueError(mode)


def basis(api, entries):
    model = api.model
    tok = api.processor.tokenizer
    outputs = []
    for start in range(0, len(entries), 128):
        ids = [torch.tensor(tok.encode(e["question"].strip(), add_special_tokens=False))
               for e in entries[start:start+128]]
        padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
        valid = torch.arange(padded.shape[1])[None, :] < torch.tensor([len(x) for x in ids])[:, None]
        q = model.get_input_embeddings().weight[padded.to(api.device)].float()
        outputs.append(model._question_summary(q, valid.to(api.device)).cpu())
    return fit(torch.cat(outputs))


def evaluate(api, image, entry, mu, axis):
    from pathvqa.pathvqa_official_eval import build_prompt, extract_generated_answer
    model = api.model
    original = model._question_summary
    row = {k: entry[k] for k in ("image_id", "question_id", "question", "reference",
                                 "question_type", "answer_type")}
    row["archived"] = entry["prediction"]
    q = entry["question"]
    for mode in MODES:
        seen = []
        def altered(question, valid):
            u = original(question, valid)
            seen.append(u)
            return project(u, mu, axis, mode)
        with patch.object(model, "_question_summary", altered):
            raw = api.infer(image, build_prompt(q, ""), question=q, temperature=0, max_new_tokens=32)
        check(len(seen) == 1, "expected exactly one summary per prefill")
        if mode == "normal":
            normal = seen[0]
        else:
            torch.testing.assert_close(normal, seen[0])
        answer = normalize(extract_generated_answer(raw, "raw"))
        row[mode] = dict(raw=raw, prediction=answer, correct=answer == entry["reference"])
    return row


def report(rows):
    ids, idx = np.unique([r["image_id"] for r in rows], return_inverse=True)
    draw = np.random.default_rng(42).integers(0, len(ids), (5000, len(ids)))
    counts = np.bincount(idx)[draw].sum(1)
    def hits(mode):
        return np.array([int(r[mode]["correct"]) for r in rows])
    result = dict(n=len(rows), images=len(ids),
                  archive_mismatch=sum(r["archived"] != r["normal"]["prediction"] for r in rows))
    for mode in MODES:
        hit = hits(mode)
        delta = hit - hits("normal")
        diffs = np.bincount(idx, weights=delta)[draw].sum(1)
        result[mode] = dict(accuracy=100*hit.mean(), correct=int(hit.sum()), delta_pp=100*delta.mean(),
                            ci95=np.percentile(100*diffs/counts, [2.5,97.5]).tolist(),
                            gains=int((delta>0).sum()), losses=int((delta<0).sum()),
                            changed=sum(r[mode]["prediction"] != r["normal"]["prediction"] for r in rows))
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUNS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    binding, entries, batches, store = inputs(args.name)
    if args.check:
        print("[CHECK]", args.name, binding["method"])
        return
    from pathvqa.pathvqa_official_eval import image_fingerprint
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    out = args.out / args.name
    out.mkdir()
    api = VisualSelectionPrefixInterface(binding["checkpoint"], binding["model"])
    check(not api.model.training and api.model.ablation_mode == args.name, "model mismatch")
    mu, axis, ratio = basis(api, entries)
    save(out/"binding.json", dict(run=binding, batches=batches, modes=MODES, seed=42,
         fit="6259 Validation questions, no answers", mean=mu.tolist(), axis=axis.tolist(),
         pc1_ratio=ratio, commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    mu, axis = mu.to(api.device), axis.to(api.device)
    rows, start = [], time.monotonic()
    for n, (key, pairs) in enumerate(batches.items(), 1):
        image = store.load_image(store.samples[pairs[0][0]])
        try:
            check(image_fingerprint(image) == key, "image mismatch")
            chunk = [evaluate(api, image, entries[i], mu, axis) for i,_ in pairs]
        finally:
            image.close()
        save(out/(key+".json"), chunk)
        rows.extend(chunk)
        print(f"[PC1] {args.name} {n}/96 questions={len(rows)}/673 elapsed={time.monotonic()-start:.1f}s")
    check(len(rows) == 673 and bind(args.name) == binding, "binding changed")
    summary = dict(overall=report(rows), pc1_ratio=ratio)
    for label in ("yes/no","free-form","what","where","how","why","when","other"):
        subset = [r for r in rows if label in (r["answer_type"],r["question_type"])]
        if subset:
            summary[label] = report(subset)
    save(out/"summary.json", summary)
    print("[PC1_DONE]", args.name, ratio, summary["overall"])


if __name__ == "__main__":
    main()
