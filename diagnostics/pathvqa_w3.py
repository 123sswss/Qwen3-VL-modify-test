"""Frozen W3: mean-preserving residuals on groups of 6, 8 and 6 prefix tokens."""
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from diagnostics.pathvqa_question_audit import OUT as SOURCE, inspect, report
from diagnostics.pathvqa_value_audit import ROOT, bind, check, read, save, sha, normalize

OUT = ROOT/"w3_v1_seed44_epoch5"
SCALES = (0., .25, .5, 1.)


def grouped(module, x, base, scale):
    parts = torch.stack([F.linear(a,w) for a,w in zip(x.split(64,1), module.weight.split(64,1))],1)
    center = (6*parts[:,0]+8*parts[:,1]+6*parts[:,2])/20
    shift = base[:,None] + scale*(parts-center[:,None])
    return torch.cat([shift[:,i:i+1].expand(-1,n,-1) for i,n in enumerate((6,8,6))],1)


def geometry(shift, base):
    x = shift[0].cpu().double()
    torch.testing.assert_close(x.mean(0),base[0].cpu().double(),rtol=1e-5,atol=1e-5)
    gram = x @ x.T
    energy = gram.trace().clamp_min(1e-20)
    units = F.normalize(x,dim=1)
    return dict(rank=float(energy.square()/gram.square().sum().clamp_min(1e-40)),
                cosine=float((units@units.T).triu(1).sum()/190),
                residual=float((x-x.mean(0)).square().sum()/energy))


@contextmanager
def writing(model, scale):
    stats = []
    def hook(module,args,output):
        x, = args
        check(x.shape==(1,192) and output.shape==(1,2560),"unexpected write head")
        shifts = grouped(module,x,output,scale)
        stats.append(geometry(shifts,output))
        if scale:
            return shifts
    handle = model.prefix_output.register_forward_hook(hook)
    try:
        yield stats
    finally:
        handle.remove()


def evaluate(interface,image,entries,ids,pairs):
    from pathvqa.pathvqa_official_eval import build_prompt, extract_generated_answer
    results = []
    for scale in SCALES:
        with writing(interface.model,scale) as stats:
            if pairs:
                rows = inspect(interface,image,entries,pairs)
                for r in rows:
                    r.pop("maps")
                check(len(stats)==4*len(ids),"unexpected swap count")
            else:
                rows = []
                for i in ids:
                    e = entries[i]
                    q = e["question"]
                    raw = interface.infer(image,build_prompt(q,None),max_new_tokens=32,temperature=0,question=q)
                    pred = normalize(extract_generated_answer(raw,"raw"))
                    rows.append(dict(question_id=e["question_id"], image_id=e["image_id"],
                                     question_type=e["question_type"],archived=e["prediction"],
                                     normal=dict(raw=raw,prediction=pred,correct=pred==e["reference"])))
                check(len(stats)==len(ids),"unexpected prefill count")
            # inspect runs all normal prefills before any swaps.
            for row,diag in zip(rows,stats):
                row["geometry"] = diag
            results.append(rows)
    return results


def summarize(groups, screen):
    sets = [[r for g in groups for r in g[i]] for i in range(len(SCALES))]
    base = sets[0]
    ids = [r["question_id"] for r in base]
    images,idx = np.unique([r["image_id"] for r in base],return_inverse=True)
    w = np.random.default_rng(42).multinomial(len(images),np.full(len(images),1/len(images)),size=5000)
    den = w @ np.bincount(idx)
    types = np.array([r["question_type"] for r in base])
    def hits(rows):
        return np.array([int(r["normal"]["correct"]) for r in rows])
    result = dict(n=len(ids),images=len(images),archive_mismatches=sum(
        r["normal"]["prediction"]!=r["archived"] for r in base),scales={})
    for scale,rows in zip(SCALES,sets):
        check([r["question_id"] for r in rows]==ids,"paired id mismatch")
        hit = hits(rows)
        diff = hit-hits(base)
        draws = (w @ np.bincount(idx,weights=diff))/den
        s = result["scales"][str(scale)] = dict(correct=int(hit.sum()),accuracy=100*hit.mean(),
            delta_pp=100*diff.mean(),ci95=np.percentile(100*draws,[2.5,97.5]).tolist(),
            gains=int(sum(diff>0)),losses=int(sum(diff<0)),
            geometry={k:float(np.median([r["geometry"][k] for r in rows])) for k in rows[0]["geometry"]},
            breakdown={k:100*hit[types==k].mean() for k in sorted(set(types))})
        if any(types!="yes/no"):
            s["free_form"]=100*hit[types!="yes/no"].mean()
        if screen:
            s["swap"]=report(rows)
        print(f"lambda={scale} {s['correct']}/{len(ids)} accuracy={s['accuracy']:.4f} delta={s['delta_pp']:+.4f} CI={s['ci95']} {s['geometry']}")
    return result


@torch.inference_mode()
def main():
    from pathvqa.data_pipeline import PathVQAParquetStore
    from pathvqa.pathvqa_official_eval import image_fingerprint
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    torch.set_num_threads(2)
    info = bind("v1")
    src = read(SOURCE/"binding.json")
    batches = src["batches"]
    check(src["run"]==info and len(batches)==96 and sum(map(len,batches.values()))==673,"F1 binding")
    binding = dict(run=info,source=sha(SOURCE/"binding.json"),scales=list(SCALES),
                   commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    meta = OUT/"binding.json"
    if meta.exists():
        check(binding==read(meta),"binding changed")
    else:
        save(meta,binding)
    entries = read(Path(info["comparisons"]))
    store = PathVQAParquetStore("/root/autodl-tmp/dataset/pathVQA","validation")
    images = defaultdict(list)
    check(len(entries)==len(store.samples)==6259,"validation length")
    for i,(e,r) in enumerate(zip(entries,store.samples)):
        check(r["question_id"]==e["question_id"] and r["question"]==e["question"]
              and normalize(r["answer"])==e["reference"],"archive mismatch")
        images[e["image_id"]].append(i)
    check(len(images)==832,"image count")
    for key,pairs in batches.items():
        check([i for i,j in pairs]==images[key] and all(j in images[key] for i,j in pairs),"F1 pair mismatch")
    groups,interface,start = [],None,time.monotonic()
    for n,key in enumerate([*batches,*(k for k in images if k not in batches)],1):
        check(len(key)==64 and all(c in "0123456789abcdef" for c in key),"image id")
        ids = images[key]
        path = OUT/(key+".json")
        if not path.exists():
            if interface is None:
                interface = VisualSelectionPrefixInterface(info["checkpoint"],info["model"])
            image = store.load_image(store.samples[ids[0]])
            try:
                check(image_fingerprint(image)==key,"image mismatch")
                save(path,evaluate(interface,image,entries,ids,batches.get(key)))
            finally:
                image.close()
        group = read(path)
        check(len(group)==4 and all([r["question_id"] for r in rows]==[entries[i]["question_id"] for i in ids]
                                    for rows in group),"resume mismatch")
        groups.append(group)
        print(f"[W3] images={n}/832 elapsed={time.monotonic()-start:.0f}s")
        if n==96:
            save(OUT/"screen.json",summarize(groups,True))
            print("[W3_SCREEN_DONE] 673 questions")
    check(bind("v1")==info,"V1 changed")
    save(OUT/"summary.json",summarize(groups,False))
    print("[W3_DONE]",OUT.resolve())


if __name__=="__main__":
    main()
