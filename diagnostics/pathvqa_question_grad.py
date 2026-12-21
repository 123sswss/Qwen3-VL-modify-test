"""Fixed-weight PathVQA training-loss gradients at the four question branches."""
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch

from diagnostics.pathvqa_value_audit import ROOT, bind, check, read, save, sha
from pathvqa.pathvqa_vqa_metric import question_type

OUT = ROOT / "question_grad_seed44_train256_strict"
MODULES = ("text_projection", "question_depthwise", "question_pointwise", "question_norm", "question_pool")
NAMES = ("v1","d2","e4b")


def sample(source):
    from pathvqa.pathvqa_official_eval import image_fingerprint
    pools = {k:[] for k in ("yes/no","what","where","rest")}
    for i, r in enumerate(source.data):
        t = question_type(r["question"], r["answer"])
        pools[t if t in pools else "rest"].append(i)
    rng = random.Random(42)
    for pool in pools.values():
        rng.shuffle(pool)
    seen, rows = set(), []
    for _ in range(8):
        part = []
        for key, count in (("where",4),("rest",2),("what",12),("yes/no",14)):
            while count:
                i = pools[key].pop()
                r = source.data[i]
                im = source.load_image(r)
                try:
                    image_id = image_fingerprint(im)
                finally:
                    im.close()
                if image_id in seen:
                    continue
                seen.add(image_id)
                part.append(dict(index=i, id=r["question_id"], image=image_id, group=key,
                                 question=r["question"], answer=r["answer"]))
                count -= 1
        rng.shuffle(part)
        rows.extend(part)
    return rows


def flat(grads):
    return torch.cat([g.detach().flatten().float() for g in grads])


def split_grad(model, forward):
    branches, handles, shared = [], [], []
    def hook(module, args):
        u, = args
        shared.append(u)
        branches.append(u.clone())
        return (branches[-1],)
    # Forward execution order is Gate, Q5, Q11, Q17.
    seen = []
    def tap(m, args):
        seen.append(m)
        return hook(m,args)
    modules = [model.layer_gate,*model.query_heads]
    try:
        handles = [m.register_forward_pre_hook(tap) for m in modules]
        loss = forward()
    finally:
        for h in handles:
            h.remove()
    check(seen == modules and all(u is shared[0] for u in shared), "unexpected branch order")
    params = [p for name in MODULES for p in getattr(model,name).parameters()]
    grad = torch.autograd.grad
    # Normal full-loss derivative and all four input derivatives in one traversal.
    normal = grad(loss, [*branches,shared[0],*params], retain_graph=True)
    u = torch.stack([g.flatten() for g in normal[:4]])
    paths = torch.stack([flat(grad(shared[0],params,grad_outputs=g,retain_graph=i<3))
                         for i,g in enumerate(normal[:4])])
    errors = []
    for x,total in ((u,normal[4].flatten()),(paths,flat(normal[5:]))):
        errors.append((x.sum(0)-total).norm()/x.norm(dim=1).sum().clamp_min(1e-30))
    stats = torch.stack([loss.detach(),*errors]).tolist()
    check(max(stats[1:])<1e-4 and all(abs(z)<float("inf") for z in stats), f"closure failed {stats}")
    return u.detach().cpu(), paths.cpu(), stats


def describe(x):
    # Rows are gate, Q5, Q11, Q17. Store per-branch norms and all pairwise cosines.
    x = x.double()
    q = x[1:].sum(0)
    z = torch.stack([*x,q,q+x[0]])
    norms = z.norm(dim=1)
    cos = (z @ z.T)/(norms[:,None]*norms[None,:])
    result = dict(norm=norms.tolist())
    for k,i,j in (("gq",0,4),("tq",5,4),("tg",5,0),("g5",0,1),("g11",0,2),
                  ("g17",0,3),("5_11",1,2),("5_17",1,3),("11_17",2,3)):
        result[k] = float(cos[i,j]) if norms[i]*norms[j]>0 else None
    result["ratio"] = float(norms[0]/norms[4]) if norms[4]>0 else None
    result["eta"] = float(norms[5]/(norms[0]+norms[4])) if norms[5]>0 else 0.
    return result


def parameter_stats(model, paths):
    result = {"encoder":describe(paths)}
    pos = 0
    for name in MODULES:
        n = sum(p.numel() for p in getattr(model,name).parameters())
        result[name] = describe(paths[:,pos:pos+n])
        pos += n
    check(pos==paths.size(1), "parameter layout")
    return result


def main(name):
    from pathvqa.train_visual_selection_prefix import RawQuestionDataset, RawQuestionCollator, PathVQADataset
    from pathvqa.answer_supervision import answer_forward
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    check(name in NAMES, name)
    torch.set_num_threads(2)
    # Four separate encoder VJPs must add up to the joint backward.
    # Avoid TF32 rounding the incoming gradients at the Conv1d kernels.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(44)
    info = bind(name)
    run = Path(info["checkpoint"]).parents[1]
    interface = VisualSelectionPrefixInterface(info["checkpoint"], info["model"])
    model = interface.model
    model.eval()
    model.base_model.config.use_cache = False
    for h in model._first_grad_handles:
        h.remove()
    model._first_grad_handles.clear()
    source = PathVQADataset(processor=interface.processor,data_root=Path("/root/autodl-tmp/dataset/pathVQA"),
                            split="train",ce_enabled=True,seed=42,deterministic_sampling=True,max_length=2048)
    dataset = RawQuestionDataset(source,interface.processor.tokenizer,answer_90_10=True)
    collate = RawQuestionCollator(interface.processor)
    rows = sample(source)
    check(rows == read(ROOT/"question_grad_seed44_train256/sample.json"), "sample drift from first attempt")
    meta = OUT/"sample.json"
    if meta.exists():
        check(read(meta)==rows,"sample drift")
    else:
        save(meta,rows)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    for epoch in (3,4,5):
        ck = run/"checkpoints"/f"epoch_{epoch}"
        weights = ck/"visual_selection_prefix.pt"
        path = OUT/f"{name}_{epoch}.json"
        binding = dict(commit=commit,checkpoint=str(ck),sha=sha(weights),sample=sha(meta),
                       config=sha(ck/"visual_selection_prefix_config.json"),method=info["method"])
        if path.exists():
            check(read(path)["binding"]==binding,"resume mismatch")
            continue
        model.load_v1(ck)
        records, batches = [], []
        start = time.monotonic()
        for j,r in enumerate(rows,1):
            batch = collate([dataset[r["index"]]])
            batch = {k:v.to(interface.device,dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                     for k,v in batch.items()}
            u,paths,stats = split_grad(model,lambda:answer_forward(model,batch)[0])
            records.append(dict(id=r["id"],group=r["group"],loss=stats[0],closure=stats[1:],
                                u=describe(u),**parameter_stats(model,paths)))
            if j%32==1:
                acc = torch.zeros_like(paths,dtype=torch.float64)
            acc.add_(paths)
            if j%32==0:
                batches.append(parameter_stats(model,acc/32))
                print(f"[GRAD] {name} epoch={epoch} {j}/256 elapsed={time.monotonic()-start:.1f}s")
        check(binding["sha"]==sha(weights) and all(p.grad is None for p in model.parameters()),"mutation")
        save(path,dict(binding=binding,records=records,batches=batches))
        print(f"[GRAD_DONE] {name} epoch={epoch}")


if __name__ == "__main__":
    main(sys.argv[1])
