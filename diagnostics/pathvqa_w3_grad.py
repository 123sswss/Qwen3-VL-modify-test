"""Frozen W3: cross forward scale {0,.5} and local write Jacobian {0,.5}."""
import json
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import torch
from diagnostics.pathvqa_question_grad import ROOT, check, read, save, sha, sample, flat

CK = ROOT / "WG/20261221_115122_7160/w3/checkpoints/epoch_5"
OUT = ROOT / "w3_grad_seed44_epoch5_train256"
SIZES = (6, 8, 6)
LAYERS = (5, 11, 17)


def groups(model):
    return dict(write=list(model.prefix_output.parameters()),
                gate=list(model.layer_gate.parameters()),
                encoder=model.trainable_parameter_groups()["question_context"],
                query=list(model.query_heads.parameters()),
                key=[*model.key_heads.parameters(), *model.key_norms.parameters()],
                value=[*model.value_blocks.parameters(), *model.value_norms.parameters()])


def measure(model, forward, scale):
    captured = []
    original = model._prefix_shift
    def tap(c):
        shift = original(c)
        captured.append((c, shift))
        return shift
    model.w3_eval_scale = scale
    with patch.object(model, "_prefix_shift", tap):
        loss = forward()
    (c, shift), = captured
    grad = torch.autograd.grad
    g, = grad(loss, shift, retain_graph=True)
    total = g.sum(1)
    chunks = g.split(SIZES, 1)
    residual = [0.5 * (chunk.sum(1) - n / 20 * total) for n, chunk in zip(SIZES, chunks)]
    # Replay only the tiny write Jacobian. Both paths receive the identical downstream g.
    model.w3_eval_scale = 0.5
    grouped = shift if scale == 0.5 else original(c)
    shared = model.prefix_output(c.relu())
    blocks = groups(model)
    params = [p for ps in blocks.values() for p in ps]
    a = grad(shared, [c, *params], total, retain_graph=True)
    b = grad(grouped, [c, *params], g)
    sizes = [len(ps) for ps in blocks.values()]
    result = {}
    start = 1
    for name, size in zip(blocks, sizes):
        result[name] = torch.stack([flat(v[start:start+size]) for v in (a,b)])
        start += size
    errors = []
    for i, (layer, w, r) in enumerate(zip(LAYERS, model.prefix_output.weight.detach().chunk(3,1), residual)):
        sl = slice(64*i, 64*(i+1))
        result[f"part{layer}"] = torch.stack([total.flatten(), (total+r).flatten()])
        result[f"cond{layer}"] = torch.stack([v[0][:,sl].flatten() for v in (a,b)])
        for v, upstream in ((a,total),(b,total+r)):
            predicted = (upstream @ w) * (c.detach()[:,sl] > 0)
            errors.append((predicted-v[0][:,sl]).norm()/v[0].norm().clamp_min(1e-20))
    errors.append(sum(residual).norm()/total.norm().clamp_min(1e-20))
    return result, float(loss.detach()), float(torch.stack(errors).max())


def report(x):
    # A shared, B backward only, C forward only, D normal W3.
    a,b,c,d = x.double()
    def pair(u,v):
        def cos(y,z):
            return (y @ z)/(y.norm()*z.norm()).clamp_min(1e-30)
        return torch.stack([(v-u).norm()/u.norm().clamp_min(1e-30), cos(u,v),
                            cos(u,v-u), v.norm()/u.norm().clamp_min(1e-30)])
    return torch.stack([pair(a,b),pair(a,c),pair(c,d),pair(a,d),pair(b,d)])


def main():
    from pathvqa.train_visual_selection_prefix import RawQuestionDataset, RawQuestionCollator, PathVQADataset
    from pathvqa.answer_supervision import answer_forward
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(44)
    weights = CK/"visual_selection_prefix.pt"
    digest = sha(weights)
    check(digest=="a5cc0eaac5fa6a63bc41f698ee43416a61f36ce04ce92285bc3b437c7b8fca81", "checkpoint")
    archive = ROOT/"question_grad_seed44_train256_strict/sample.json"
    interface = VisualSelectionPrefixInterface(str(CK), "/root/autodl-tmp/model")
    model = interface.model.eval()
    check(model.wg_variant=="w3", "variant")
    model.base_model.config.use_cache = False
    for h in model._first_grad_handles:
        h.remove()
    model._first_grad_handles.clear()
    source = PathVQADataset(processor=interface.processor,data_root=Path("/root/autodl-tmp/dataset/pathVQA"),
                            split="train",ce_enabled=True,seed=42,deterministic_sampling=True,max_length=2048)
    dataset = RawQuestionDataset(source,interface.processor.tokenizer,answer_90_10=True)
    collate = RawQuestionCollator(interface.processor)
    rows = sample(source)
    check(rows == read(archive) and len(rows)==256, "sample drift")
    summary = dict(checkpoint=str(CK),weights=digest,sample=sha(archive),
                   commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   pairs=["AB","AC","CD","AD","BD"],metrics=["relative_delta","cos","cos_delta","norm_ratio"],
                   records=[],batches=[])
    start = time.monotonic()
    for j,r in enumerate(rows,1):
        batch = collate([dataset[r["index"]]])
        batch = {k:v.to(interface.device,dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                 for k,v in batch.items()}
        def forward():
            return answer_forward(model,batch)[0]
        ab,l0,e0 = measure(model,forward,0.)
        cd,l1,e1 = measure(model,forward,.5)
        x = {k:torch.cat([ab[k],cd[k]]) for k in ab}
        if j%32==1:
            acc = {k:torch.zeros_like(v,dtype=torch.float64) for k,v in x.items()}
        for k,v in x.items():
            acc[k].add_(v)
        def describe(data):
            stats = torch.stack([report(v) for v in data.values()]).tolist()
            return dict(zip(data,stats))
        summary["records"].append(dict(id=r["id"],group=r["group"],loss=[l0,l1],
                                        errors=[e0,e1],stats=describe(x)))
        if j%32==0:
            summary["batches"].append(describe(acc))
            save(OUT/"results.json",summary)
            print(f"[W3_GRAD] {j}/256 elapsed={time.monotonic()-start:.1f}s")
    check(sha(weights)==digest and all(p.grad is None for p in model.parameters()),"mutation")
    print("[W3_GRAD_DONE]",max(max(r["errors"]) for r in summary["records"]))


if __name__=="__main__":
    main()
