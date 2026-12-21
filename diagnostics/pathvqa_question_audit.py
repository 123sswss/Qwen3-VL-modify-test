"""Frozen V1 same-image question sensitivity screen, Validation only."""
import math
import random
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from diagnostics.pathvqa_value_audit import (
    LAYERS, ROOT, bind, check, cosine, medians, normalize, read, save,
)

OUT = ROOT / "question_audit_v1_seed44_epoch5_96"
MODES = ("normal", "query", "gate", "both")


def sample(entries):
    images = defaultdict(list)
    for i, e in enumerate(entries):
        images[e["image_id"]].append(i)
    check(len(images) == 832, "unexpected Validation images")
    text = [" ".join(e["question"].casefold().split()) for e in entries]
    eligible = sorted(k for k, ids in images.items() if len({text[i] for i in ids}) > 1)
    rng = random.Random(42)
    batches = {}
    for k in rng.sample(eligible, 96):
        ids = images[k]
        batches[k] = [(i, rng.choice([j for j in ids if text[j] != text[i]])) for i in ids]
    return batches


@torch.inference_mode()
def run(interface, image, entry, mode, donor=None):
    from pathvqa.pathvqa_official_eval import build_prompt, extract_generated_answer
    model = interface.model
    check(model.diagnostic_probe is None and mode in MODES, "unexpected probe or mode")
    handles, state = [], {}

    def capture(key, swap=False):
        def hook(module, args, output):
            check(key not in state, "expected single prefill")
            if key == "beta":
                state["u"] = args[0].detach().float().cpu().flatten()
            val = donor[key].to(output) if swap else output
            state[key] = val.detach().cpu().clone()
            if swap:
                return val
        return hook

    probe = model.diagnostic_probe = {}
    try:
        handles.append(model.layer_gate.register_forward_hook(capture("beta", mode in ("gate", "both"))))
        for l, q, k in zip(LAYERS, model.query_heads, model.key_heads):
            handles.append(q.register_forward_hook(capture(f"q{l}", mode in ("query", "both"))))
            if mode == "normal":
                handles.append(k.register_forward_hook(capture(f"k{l}")))
        question = entry["question"]
        raw = interface.infer(image, build_prompt(question, None), max_new_tokens=32,
                              temperature=0, question=question)
    finally:
        for h in handles:
            h.remove()
        model.diagnostic_probe = None
    pred = normalize(extract_generated_answer(raw, "raw"))
    state["answer"] = dict(raw=raw, prediction=pred, correct=pred == entry["reference"])
    state["grid"] = probe["grid"].flatten().tolist()
    state["gate"] = probe["layer_weights"].flatten()
    state["shift"] = probe["shift"].flatten()
    for l in LAYERS:
        state[f"map{l}"] = probe[f"map{l}"][0].flatten()
        state[f"z{l}"] = probe[f"summary{l}"].flatten()
        if mode == "normal":
            q = state[f"q{l}"].float().flatten()
            logits = (state.pop(f"k{l}").float()*q).sum(-1)/math.sqrt(q.numel())
            patch = state[f"patch{l}"] = logits.softmax(0)
            state[f"logits{l}"] = logits - logits.mean()
            torch.testing.assert_close(patch.view(-1, 4).sum(1), state[f"map{l}"], atol=1e-5, rtol=1e-4)
    return state


def metrics(a, b):
    t, h, w = a["grid"]
    check(t == 1 and b["grid"] == a["grid"], "image geometry")
    stats = {"gate_tv": float((a["gate"]-b["gate"]).abs().sum()/2)}
    for key in ["u", "shift"] + [f"{tag}{l}" for l in LAYERS for tag in ("q", "logits", "z")]:
        x, y = a[key].float().flatten(), b[key].float().flatten()
        stats[key+"_cos"] = cosine(x, y)
        stats[key+"_rel"] = float((x-y).norm()/x.norm().clamp_min(1e-8))
    for l in LAYERS:
        for tag in ("patch", "map"):
            key = f"{tag}{l}"
            p, q = a[key], b[key]
            m = (p+q)/2
            entropy = lambda v: -(v*v.clamp_min(1e-30).log2()).sum()
            stats[key+"_js_bits"] = float((entropy(m)-(entropy(p)+entropy(q))/2).clamp_min(0))
            stats[key+"_tv"] = float((p-q).abs().sum()/2)
            n = math.ceil(p.numel()/10)
            stats[key+"_top_overlap"] = len(set(p.topk(n).indices.tolist()) & set(q.topk(n).indices.tolist()))/n
            if tag == "map":
                y, x = torch.meshgrid((torch.arange(h//2)+.5)/(h//2),
                                      (torch.arange(w//2)+.5)/(w//2), indexing="ij")
                stats[key+"_center"] = float((torch.stack([y,x]).flatten(1) @ (p-q)).norm())
    return stats


def inspect(interface, image, entries, pairs):
    normal = {i: run(interface, image, entries[i], "normal") for i, _ in pairs}
    rows = []
    for i, j in pairs:
        e, d = entries[i], entries[j]
        a, b = normal[i], normal[j]
        row = {k: e[k] for k in ("question_id", "image_id", "question", "reference", "question_type")}
        row.update(donor_id=d["question_id"], donor_question=d["question"],
                   same_type=e["question_type"] == d["question_type"], archived=e["prediction"],
                   normal=a["answer"], stats=metrics(a, b), grid=a["grid"], gate_weights=a["gate"].tolist(),
                   maps={k: v.tolist() for k, v in a.items() if k.startswith(("patch", "map"))})
        for mode in MODES[1:]:
            s = run(interface, image, e, mode, b)
            for key in ("u", "gate", *(f"map{l}" for l in LAYERS), *(f"z{l}" for l in LAYERS)):
                target = a if key == "u" or (mode == "query" and key == "gate") or (
                    mode == "gate" and key != "gate") else b
                torch.testing.assert_close(s[key], target[key], rtol=1e-4, atol=1e-5)
            if mode == "both":
                torch.testing.assert_close(s["shift"], b["shift"], rtol=1e-4, atol=1e-5)
            row[mode] = s["answer"]
            row["stats"][mode+"_shift_delta"] = float((s["shift"]-a["shift"]).norm()/a["shift"].norm().clamp_min(1e-8))
        rows.append(row)
    return rows


def report(rows):
    ids, idx = np.unique([r["image_id"] for r in rows], return_inverse=True)
    weights = np.random.default_rng(42).multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=5000)
    counts = weights @ np.bincount(idx)
    result = dict(n=len(rows), images=len(ids), medians=medians(rows),
                  archive_mismatch=sum(r["archived"] != r["normal"]["prediction"] for r in rows))
    base = np.array([int(r["normal"]["correct"]) for r in rows])
    for mode in MODES:
        hit = np.array([int(r[mode]["correct"]) for r in rows])
        delta = hit-base
        draws = weights @ np.bincount(idx, weights=delta)
        result[mode] = dict(accuracy=100*hit.mean(), delta_pp=100*delta.mean(),
                            ci95=np.percentile(100*draws/counts, [2.5,97.5]).tolist(),
                            gains=int((delta>0).sum()), losses=int((delta<0).sum()),
                            changed=sum(r[mode]["prediction"] != r["normal"]["prediction"] for r in rows))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("v1","e4b"), default="v1")
    name = parser.parse_args().model
    out = ROOT/f"question_audit_{name}_seed44_epoch5_96"
    from pathvqa.data_pipeline import PathVQAParquetStore
    from pathvqa.pathvqa_official_eval import image_fingerprint
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    info = bind(name)
    entries = read(Path(info["comparisons"]))
    store = PathVQAParquetStore("/root/autodl-tmp/dataset/pathVQA", "validation")
    check(len(entries) == len(store.samples) == 6259, "Validation count")
    batches = sample(entries)
    if name == "e4b":
        check(info["weights"] == "d6e1054d84211ef1fc7851d082b8391162a2368938ccf6578c2d57beaeb33897", "E4B weights")
        batches = read(OUT/"binding.json")["batches"]
        check(len(batches)==96 and sum(map(len,batches.values()))==673, "V1 sample")
        for key,pairs in batches.items():
            ref = read(OUT/(key+".json"))
            check(len(ref)==len(pairs), "V1 row count")
            for row,(i,j) in zip(ref,pairs):
                check(entries[i]["image_id"]==entries[j]["image_id"]==key
                      and all(row[k]==entries[i][k] for k in
                              ("question_id","question","reference","question_type","image_id"))
                      and row["donor_id"]==entries[j]["question_id"]
                      and row["donor_question"]==entries[j]["question"], "V1 pair mismatch")
    meta = out/"binding.json"
    binding = dict(run=info, batches={k:list(map(list,v)) for k,v in batches.items()},
                   commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    if meta.exists():
        check(read(meta) == binding, "resume binding changed")
    else:
        save(meta, binding)
    interface, rows, start = None, [], time.monotonic()
    print("[F1/F2] 96 images", sum(map(len,batches.values())), "questions x4")
    for n, (key, pairs) in enumerate(batches.items(), 1):
        check(len(key)==64 and all(c in "0123456789abcdef" for c in key), "bad fingerprint")
        path = out/(key+".json")
        for i, _ in pairs:
            r, e = store.samples[i], entries[i]
            check(r["question_id"] == e["question_id"] and r["question"] == e["question"]
                  and normalize(r["answer"]) == e["reference"], "metadata mismatch")
        if not path.exists():
            if interface is None:
                interface = VisualSelectionPrefixInterface(info["checkpoint"], info["model"])
            image = store.load_image(store.samples[pairs[0][0]])
            try:
                check(image_fingerprint(image) == key, "image mismatch")
                save(path, inspect(interface, image, entries, pairs))
            finally:
                image.close()
        chunk = read(path)
        check([(r["question_id"],r["donor_id"]) for r in chunk] ==
              [(entries[i]["question_id"],entries[j]["question_id"]) for i,j in pairs], "resume mismatch")
        rows.extend(chunk)
        print(f"[F1/F2] {n}/96 questions={len(rows)} elapsed={time.monotonic()-start:.0f}s")
    check(bind(name) == info, "binding changed")
    summary = {"overall":report(rows)}
    for same, label in [(True,"same_type"), (False,"cross_type")]:
        part = [r for r in rows if r["same_type"] == same]
        if part:
            summary[label] = report(part)
    save(out/"summary.json", summary)
    for mode in MODES:
        print(mode, summary["overall"][mode])
    print("[F1_F2_DONE]", out.resolve())


if __name__ == "__main__":
    main()
