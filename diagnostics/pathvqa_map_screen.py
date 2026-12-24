"""Six paired post-merger map interventions, W3/A1 seed44, frozen Validation only."""
import argparse
import hashlib
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from diagnostics.pathvqa_question_audit import OUT as PAIRS, sample
from diagnostics.pathvqa_value_audit import LAYERS, ROOT, check, cosine, medians, normalize, read, save, sha


RUNS = dict(w3=ROOT/"WG/20261221_115122_7160/w3",
            a1=ROOT/"WG/token_reading_20261224_103011_45330/a1")
MODES = ("normal", "cycle", "only17", "mean", "shuffle", "donor")
FIELDS = ("image_id", "question_id", "question", "question_type", "answer_type", "reference")


def bind(name):
    run = RUNS[name]
    ck = run/"checkpoints/epoch_5"
    ev = run/"eval_validation_no_instruction/epoch_5"
    cfg = ck/"visual_selection_prefix_config.json"
    refs = ev/"pathvqa_comparisons.json"
    c, t, s = read(cfg), read(run/"train_report.json"), read(ev/"pathvqa_summary.json")
    expected = "visual_selection_prefix_p20_v1_w3" + ("_a1" if name == "a1" else "")
    check(c["method"] == t["method"] == expected and c["wg_variant"] == "w3"
          and tuple(c["layers"]) == LAYERS and t["epochs"] == 5 and t["data_seed"] == 42
          and c["init_seed"] == t["model_seed"] == 44 and t["loss_policy"]["answer_mean"] == .9, str(ck))
    check(Path(s["checkpoint"]).resolve() == ck.resolve() and s["count"] == 6259
          and s["split"] == "validation" and s["instruction"] is None and s["max_new_tokens"] == 32
          and s["temperature"] == 0 and s["answer_mode"] == "raw", str(ev))
    return dict(checkpoint=str(ck), model=s["base_model"], comparisons=str(refs), archive=sha(refs),
                weights=sha(ck/"visual_selection_prefix.pt"), config=sha(cfg), method=expected)


def inputs():
    from pathvqa.data_pipeline import PathVQAParquetStore
    info = {m: bind(m) for m in RUNS}
    entries = {m: read(Path(i["comparisons"])) for m,i in info.items()}
    batches = read(PAIRS/"binding.json")["batches"]
    check(len(batches) == 96 and sum(map(len, batches.values())) == 673, "sample size")
    check(len(entries["w3"]) == len(entries["a1"]) == 6259, "archive size")
    check({k: list(map(list,v)) for k,v in sample(entries["w3"]).items()} == batches, "F1/F2 pairs")
    store = PathVQAParquetStore("/root/autodl-tmp/dataset/pathVQA", "validation")
    for key, pairs in batches.items():
        check(len(key) == 64 and all(c in "0123456789abcdef" for c in key), "image fingerprint")
        for i,j in pairs:
            e, f, r = entries["w3"][i], entries["a1"][i], store.samples[i]
            check(all(e[k] == f[k] for k in FIELDS) and e["image_id"] == entries["w3"][j]["image_id"] == key
                  and e["question_id"] == r["question_id"] and e["question"] == r["question"]
                  and e["reference"] == normalize(r["answer"]), "question mismatch")
    return info, entries, batches, store


def interventions(a, donor, key):
    seed = int.from_bytes(hashlib.sha256(("42:"+key).encode()).digest()[:8], "big")
    perm = torch.randperm(a.shape[1], generator=torch.Generator().manual_seed(seed))
    return dict(cycle=a[[1,2,0]], only17=a[2:].expand_as(a),
                mean=a.mean(0, keepdim=True).expand_as(a), shuffle=a[:,perm], donor=donor)


@torch.inference_mode()
def run(interface, image, entry, maps=None):
    from pathvqa.pathvqa_official_eval import build_prompt, extract_generated_answer
    model = interface.model
    check(not model.training and model.diagnostic_probe is None, "unexpected diagnostic state")
    probe = model.diagnostic_probe = {}
    if maps is not None:
        probe["override_merged_maps"] = maps
    try:
        q = entry["question"]
        raw = interface.infer(image, build_prompt(q, ""), question=q, temperature=0, max_new_tokens=32)
    finally:
        model.diagnostic_probe = None
    pred = normalize(extract_generated_answer(raw, "raw"))
    used = torch.stack([probe[f"map{l}"][0] for l in LAYERS])
    if maps is not None:
        check(torch.equal(used, maps), "intervention not applied")
    return dict(answer=dict(raw=raw, prediction=pred, correct=pred == entry["reference"]),
                maps=used, gate=probe["layer_weights"], condition=probe["condition"],
                z=torch.cat([probe[f"summary{l}"] for l in LAYERS]), shift=probe["shift"])


def metrics(a, b):
    torch.testing.assert_close(a["gate"], b["gate"], atol=1e-6, rtol=1e-5)
    stats = {}
    for l,p,q in zip(LAYERS,a["maps"],b["maps"]):
        stats[f"tv{l}"] = float((p-q).abs().sum()/2)
        mid = (p+q)/2
        def entropy(v):
            return -(v*v.clamp_min(1e-30).log2()).sum()
        stats[f"js{l}"] = float((entropy(mid)-(entropy(p)+entropy(q))/2).clamp_min(0))
        k = (len(p)+9)//10
        stats[f"top{l}"] = len(set(p.topk(k).indices.tolist()) & set(q.topk(k).indices.tolist()))/k
    for key in ("z","condition","shift"):
        x,y = a[key].flatten(), b[key].flatten()
        stats[key+"_cos"] = cosine(x,y)
        stats[key+"_rel"] = float((x-y).norm()/x.norm().clamp_min(1e-8))
    return stats


def inspect(interface, image, entries, pairs):
    normal = {i:run(interface,image,entries[i]) for i,_ in pairs}
    rows = []
    for i,j in pairs:
        e, a = entries[i], normal[i]
        row = {k:e[k] for k in FIELDS}
        row.update(normal=a["answer"], archived=e["prediction"], donor_id=entries[j]["question_id"],
                   gate=a["gate"].flatten().tolist(), stats={})
        for mode,maps in interventions(a["maps"],normal[j]["maps"],e["image_id"]).items():
            b = run(interface,image,e,maps)
            row[mode] = b["answer"]
            if mode == "donor":
                torch.testing.assert_close(b["z"], normal[j]["z"], rtol=1e-4, atol=1e-5)
            for k,v in metrics(a,b).items():
                row["stats"][mode+"_"+k] = v
        rows.append(row)
    return rows


def report(rows):
    ids, idx = np.unique([r["image_id"] for r in rows], return_inverse=True)
    draw = np.random.default_rng(42).integers(0,len(ids),(5000,len(ids)))
    counts = np.bincount(idx)[draw].sum(1)
    base = np.array([int(r["normal"]["correct"]) for r in rows])
    result = dict(n=len(rows), images=len(ids),
                  archive_mismatch=sum(r["archived"] != r["normal"]["prediction"] for r in rows))
    for mode in MODES:
        hit = np.array([int(r[mode]["correct"]) for r in rows])
        delta = hit-base
        diffs = np.bincount(idx,weights=delta)[draw].sum(1)
        changed = sum(r[mode]["prediction"] != r["normal"]["prediction"] for r in rows)
        result[mode] = dict(accuracy=100*hit.mean(), delta_pp=100*delta.mean(),
                            ci95=np.percentile(100*diffs/counts,[2.5,97.5]).tolist(),
                            gains=int((delta>0).sum()), losses=int((delta<0).sum()),
                            changed=changed, changed_pct=100*changed/len(rows))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["check", *RUNS])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    info, entries, batches, store = inputs()
    if args.name == "check":
        print("[CPU_CHECK] 96 images, 673 pairs", info)
        return
    from pathvqa.pathvqa_official_eval import image_fingerprint
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    name = args.name
    out = args.out/name
    out.mkdir()
    binding = info[name]
    save(out/"binding.json",dict(run=binding,batches=batches,modes=MODES,seed=42,
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    rows, start = [], time.monotonic()
    interface = VisualSelectionPrefixInterface(binding["checkpoint"],binding["model"])
    for n,(key,pairs) in enumerate(batches.items(),1):
        image = store.load_image(store.samples[pairs[0][0]])
        try:
            check(image_fingerprint(image) == key, "image mismatch")
            chunk = inspect(interface,image,entries[name],pairs)
        finally:
            image.close()
        save(out/(key+".json"),chunk)
        rows.extend(chunk)
        print(f"[MAP] {name} {n}/96 questions={len(rows)}/673 elapsed={time.monotonic()-start:.1f}s")
    check(bind(name) == binding and len(rows) == 673, "binding or sample changed")
    summary = dict(overall=report(rows), medians=medians(rows))
    for label in ("yes/no","free-form","what","where","how","why","when","other"):
        subset = [r for r in rows if label in (r["answer_type"],r["question_type"])]
        if subset:
            summary[label] = report(subset)
    save(out/"summary.json",summary)
    print("[MAP_DONE]",name,summary["overall"])


if __name__ == "__main__":
    main()
