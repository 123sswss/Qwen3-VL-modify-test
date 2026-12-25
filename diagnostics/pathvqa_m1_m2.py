"""CPU scoring audit and frozen W3 validation-only teacher-forcing diagnostic.
Token columns: gold id, argmax id, gold rank, log p(gold), log p(top),
gold minus strongest alternative, log p(im_end), max stop logit minus gold,
log probability mass of all generation stop tokens. Last row is im_end.
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path("pathvqa/outputs")
WG = ROOT / "阶段一/WG"
ABL = WG / "after_20261223_111249_3868_seed44"
RUNS = {"w3": WG/"20261221_115122_7160/w3", "c_qmap": ABL/"c_qmap",
        "image_only": ABL/"c_image_only",
        "single17": WG/"w3_controls_20261225_093520_427819/pathvqa_single17_seed44"}


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")


def folder(name):
    return RUNS[name]/"eval_validation_no_instruction/epoch_5"


def score(a, y):
    # Inputs already normalized by pathvqa_vqa_metric. English word multiset F1.
    raw = a.split()
    ref = y.split()
    hit = sum((Counter(raw) & Counter(ref)).values())
    def article(s):
        return re.sub(r"^(a|an|the) ", "", s)
    def prefix(x, z):
        return bool(x) and z.startswith(x + " ")
    def suffix(x, z):
        return bool(x) and z.endswith(" " + x)
    return [a == y, article(a) == article(y), 2*hit/max(1,len(raw)+len(ref)),
            len(raw), len(ref), prefix(a,y), prefix(y,a), suffix(a,y), suffix(y,a),
            a != y and not hit, a != y and bool(hit)]


def paired(images, delta):
    import numpy as np
    idx = np.unique(images, return_inverse=True)[1]
    size = np.bincount(idx)
    groups = np.zeros((len(size), delta.shape[1]))
    np.add.at(groups, idx, delta)
    rng = np.random.default_rng(42)
    chunks = []
    for _ in range(50):
        sample = rng.integers(len(size), size=(100,len(size)))
        chunks.append(groups[sample].sum(1)/size[sample].sum(1)[:,None])
    return np.percentile(np.vstack(chunks), [2.5,97.5], axis=0).T.tolist()


def m1(out):
    import numpy as np
    def load(p):
        rows = read(p/"pathvqa_comparisons.json")
        assert len(rows)==6259
        return {(x["question_id"],x["image_id"],x["question"],x["reference"]):x for x in rows}
    base = load(folder("w3"))
    assert len(base)==6259
    masks = {"overall":np.ones(len(base),bool)}
    for k in ["free-form","yes/no","what","where"]:
        masks[k] = np.array([k in (x["answer_type"],x["question_type"]) for x in base.values()])
    fields = "em article_em f1 words ref_words shorter longer suffix_short suffix_long zero_overlap partial".split()
    results = {}
    matrices = {}
    skip = []
    for f in sorted(ROOT.rglob("pathvqa_summary.json")):
        s = read(f)
        if s.get("split")!="validation" or s.get("answer_mode")!="raw" or s.get("count")!=6259:
            continue
        p = f.parent
        if not (p/"pathvqa_comparisons.json").exists():
            skip.append(str(p))
            continue
        r = load(p)
        if r.keys()!=base.keys():
            skip.append(str(p))
            continue
        mat = np.array([score(r[k]["prediction"], k[3]) for k in base],float)
        if abs(100*mat[:,0].mean()-s["overall_accuracy"]) >= .006:
            skip.append(str(p))
            continue
        key = str(p)
        results[key] = {"instruction":s.get("instruction"),"accuracy":s["overall_accuracy"]}
        for label,mask in masks.items():
            x = mat[mask]
            results[key][label] = dict(zip(fields, (x[:,:5].mean(0).tolist()+x[:,5:].sum(0).tolist())))
        if s.get("instruction") is None:
            matrices[key] = mat[:,:3]
    keys = list(matrices)
    for label in ["overall","free-form"]:
        mask = masks[label]
        images = [k[1] for k,ok in zip(base,mask) if ok]
        # Compare W3 minus each unprompted run in bounded blocks.
        for start in range(0,len(keys),6):
            block = keys[start:start+6]
            delta = np.hstack([matrices[str(folder("w3"))]-matrices[k] for k in block])[mask]*100
            ci = paired(images,delta)
            for i,key in enumerate(block):
                results[key][label]["w3_minus_run_ci_pp"] = ci[3*i:3*i+3]
    save(out/"m1.json",dict(results=results,skipped=skip))
    print("M1",len(results),len(keys),skip)
    for k in RUNS:
        print(k, results[str(folder(k))]["overall"])


def m2(out,name):
    import torch
    from pathvqa.train_visual_selection_prefix import RawQuestionDataset,RawQuestionCollator,PathVQADataset
    from pathvqa.answer_supervision import PREFIX_SIZE
    from pathvqa.pathvqa_vqa_metric import normalize_pathvqa_answer
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    checkpoint = RUNS[name]/"checkpoints/epoch_5"
    cfg = read(checkpoint/"visual_selection_prefix_config.json")
    assert cfg["init_seed"]==44
    api = VisualSelectionPrefixInterface(str(checkpoint),"/root/autodl-tmp/model")
    model = api.model.eval()
    model.base_model.config.use_cache = False
    source = PathVQADataset(processor=api.processor,data_root="/root/autodl-tmp/dataset/pathVQA",
                            split="validation",ce_enabled=True,seed=42,deterministic_sampling=True,max_length=2048)
    tok = api.processor.tokenizer
    ds = RawQuestionDataset(source,tok,answer_90_10=True)
    collate = RawQuestionCollator(api.processor)
    old = {x["question_id"]:x for x in read(folder(name)/"pathvqa_comparisons.json")}
    details = {x["question_id"]:x for x in read(folder(name)/"pathvqa_details.json")}
    assert len(old)==len(ds)==len(details)==6259
    eos = source.im_end_token_id
    stops = read(Path("/root/autodl-tmp/model/generation_config.json"))["eos_token_id"]
    assert eos in stops
    start = time.monotonic()
    with torch.no_grad(), (out/(name+".jsonl")).open("x",encoding="utf8") as f:
        for i,row in enumerate(source.data):
            q = row["question_id"]
            r = old[q]
            assert normalize_pathvqa_answer(row["answer"])==r["reference"]
            batch = {k:v.to(api.device,dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                     for k,v in collate([ds[i]]).items()}
            y = batch.pop("labels")[0]
            ix = y.ne(-100).nonzero().flatten()
            target = y[ix]
            logits = model(**batch).logits[0,ix+PREFIX_SIZE-1].float()
            truth = logits.gather(1,target[:,None]).flatten()
            top,ids = logits.topk(2,dim=1)
            best = logits.argmax(1)
            competitor = torch.where(ids[:,0]==target,top[:,1],top[:,0])
            logz = logits.logsumexp(1)
            eos_max = logits[:,stops].amax(1)
            rank = (logits>truth[:,None]).sum(1)+1
            values = torch.stack([target,best,rank,truth-logz,top[:,0]-logz,truth-competitor,
                                  logits[:,eos]-logz,eos_max-truth,logits[:,stops].logsumexp(1)-logz],1).tolist()
            gold = [int(v[0]) for v in values]
            choice = [int(v[1]) for v in values]
            assert gold[-1]==eos and len(gold)>1
            # First argmax divergence on a common prefix. Retokenized text is only a cross-check.
            j = next((t for t in range(len(gold)) if choice[t]!=gold[t]),None)
            raw = tok.encode(details[q]["raw_output"],add_special_tokens=False)
            h = next((t for t,(u,v) in enumerate(zip(raw+[eos],gold)) if u!=v),None)
            kind = ("exact_ids" if j is None else "extra" if j==len(gold)-1 else
                    "stop" if choice[j] in stops else "substitution")
            rec = dict(id=q,correct=r["correct"],group=r["question_type"],image=r["image_id"],
                       nll=-sum(v[3] for v in values[:-1])/(len(values)-1),stop_nll=-values[-1][3],
                       divergence=j,kind=kind,archived_divergence=h,
                       prefix_short=bool(r["prediction"]) and r["reference"].startswith(r["prediction"]+" "),
                       tokens=values)
            print(json.dumps(rec,allow_nan=False),file=f)
            if (i+1)%100==0:
                f.flush()
                print(name,i+1,round(time.monotonic()-start,1))


def summarize(out):
    import numpy as np
    result = {}
    for name in RUNS:
        rows = [json.loads(line) for line in (out/(name+".jsonl")).read_text().splitlines()]
        assert len(rows)==6259
        if name=="w3":
            ref = [r["id"] for r in rows]
        assert [r["id"] for r in rows]==ref
        for label in ("overall","free","what","where","yes/no"):
            sub = [r for r in rows if label=="overall" or r["group"]==label or
                   (label=="free" and r["group"]!="yes/no")]
            err = [r for r in sub if not r["correct"]]
            short = [r for r in err if r["prefix_short"]]
            stopped = [r for r in short if r["kind"]=="stop" and r["divergence"]==r["archived_divergence"]]
            gaps = [r["tokens"][r["divergence"]][7] for r in stopped]
            data = np.array([[r["nll"],r["stop_nll"]] for r in sub])
            if name=="w3":
                if label=="overall":
                    bases={}
                bases[label]=data
            result[name+"_"+label] = dict(n=len(sub),nll=data.mean(0).tolist(),
                w3_minus_run_ci=paired([r["image"] for r in sub],bases[label]-data),
                errors=dict(Counter(r["kind"] for r in err)),short=len(short),
                replay_stop=len(gaps),gap_le_one=sum(g<=1 for g in gaps),
                gap_median=float(np.median(gaps)) if gaps else None,
                mismatch=sum(r["divergence"]!=r["archived_divergence"] for r in sub))
    save(out/"m2.json",result)


if __name__=="__main__":
    mode, path, *args = sys.argv[1:]
    {"m1":m1,"m2":m2,"summarize":summarize}[mode](Path(path),*args)
