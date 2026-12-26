"""SLAKE validation-only S0-S3 interventions on frozen W3 C-qmap."""
import argparse
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import torch
from diagnostics.pathvqa_value_audit import ROOT, read, save, sha, check
from slake.slake_official_eval import (
    select_records, audit_samples, ImageResolver, run_timing_warmup,
    run_inference, evaluate_slake_predictions,
)

RUN = ROOT / "WG/overnight_20261224_233436_411114/slake_en_c_qmap_seed44"
CK = RUN / "checkpoints/epoch_5"
EV = RUN / "eval_validation_no_instruction/epoch_5"
DATA = Path("/root/autodl-tmp/dataset/slake")


def inputs():
    s = read(EV/"slake_summary.json")
    c = read(CK/"visual_selection_prefix_config.json")
    check(c["method"] == "visual_selection_prefix_c_qmap_w3" and c["init_seed"] == 44
          and c["wg_variant"] == "w3" and c["ablation_mode"] == "c_qmap", "checkpoint")
    check(s["total"] == 1053 and s["correct"] == 859 and s["instruction"] is None
          and Path(s["checkpoint"]).resolve() == CK.resolve() and s["answer_mode"] == "raw"
          and s["temperature"] == 0 and s["max_new_tokens"] == 32, "protocol")
    records = select_records(read(DATA/"validation.json"), "en", [], "validation")
    records = audit_samples(records, ImageResolver(DATA/"imgs"), allow_missing_images=False)
    old = read(EV/"slake_comparisons.json")
    check(len(records) == len(old) == 1053 and all(
        str(r["question_id"]) == str(o["question_id"]) and r["_slake_question"] == o["question"]
        for r,o in zip(records, old)), "validation mismatch")
    questions = [r["question"].strip() for r in read(DATA/"train.json")
                 if r["q_lang"] == "en" and r["question"].strip() and r["answer"].strip()]
    check(len(questions) == 4918, "train size")
    return s, records, old, questions


def constants(api, questions):
    model = api.model
    result = []
    for start in range(0, len(questions), 128):
        ids = [torch.tensor(api.processor.tokenizer.encode(q, add_special_tokens=False))
               for q in questions[start:start+128]]
        padded = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True)
        mask = torch.arange(padded.shape[1])[None,:] < torch.tensor([len(x) for x in ids])[:,None]
        x = model.get_input_embeddings().weight[padded.to(api.device)].float()
        result.append(model._question_summary(x, mask.to(api.device)))
    u = torch.cat(result)
    avg = u.mean(0, keepdim=True)
    beta = model.layer_gate(u).softmax(-1).mean(0, keepdim=True)
    return avg, {"s1": model.layer_gate(avg).softmax(-1), "s2": beta,
                 "s3": torch.full_like(beta, 1/3)}


def compare(rows, old):
    check(len(rows) == len(old) and all(a["question_id"] == b["question_id"]
          for a,b in zip(rows,old)), "pair order")
    return dict(gains=sum(bool(a["correct"]) and not b["correct"] for a,b in zip(rows,old)),
                losses=sum(not a["correct"] and bool(b["correct"]) for a,b in zip(rows,old)),
                changed=sum(a["normalized_predicted_answer"] != b["normalized_predicted_answer"]
                            for a,b in zip(rows,old)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    s, records, old, questions = inputs()
    if args.check:
        print("[CHECK]", len(records), len(questions), compare(old,old))
        return
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    out = args.out
    out.mkdir()
    api = VisualSelectionPrefixInterface(str(CK), s["base_model"])
    model = api.model
    check(not model.training and model.ablation_mode == "c_qmap", "model")
    avg, targets = constants(api, questions)
    save(out/"binding.json", dict(checkpoint=str(CK), weights=sha(CK/"visual_selection_prefix.pt"),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         training_questions=len(questions), mean_summary=avg.tolist(),
         gates={m:t.tolist() for m,t in targets.items()}, protocol=s))
    print("[GATES]", {m:t.tolist() for m,t in targets.items()})
    baseline = old
    for mode in ("s0","s1","s2","s3"):
        folder = out/mode
        folder.mkdir()
        print("[START]", mode)
        seen = []
        def hook(module, args, output):
            logits = targets[mode].log().expand_as(output) if mode in ("s2","s3") else output
            seen.append(logits.softmax(-1))
            return logits
        handle = model.layer_gate.register_forward_hook(hook)
        original = model._question_summary
        def question(q, valid):
            return avg.expand(q.shape[0], -1) if mode == "s1" else original(q,valid)
        try:
            with patch.object(model, "_question_summary", question):
                run_timing_warmup(records, api, 3, 32, 0., "")
                seen.clear()
                rows = run_inference(records, api, folder, 32, 0., "", "raw", False, False, False)
        finally:
            handle.remove()
        beta = torch.cat(seen)
        check(beta.shape == (1053,3), "gate count")
        if mode != "s0":
            torch.testing.assert_close(beta,targets[mode].expand_as(beta),atol=1e-6,rtol=1e-5)
        predictions = [dict(question_id=x["question_id"],answer=x["answer"]) for x in rows]
        stats, comps = evaluate_slake_predictions(records,predictions)
        stats.update(mode=mode, paired=compare(comps,baseline), gate_mean=beta.mean(0).tolist())
        if mode == "s0":
            baseline = comps
        save(folder/"slake_comparisons.json", comps)
        save(folder/"slake_summary.json", stats)
        print("[DONE]", json.dumps(stats))
    print("[SUITE_DONE]", out)


if __name__ == "__main__":
    main()
