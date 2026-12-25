"""W3 frozen diagnostics and within-run checkpoint averaging."""
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import torch
import torch.nn.functional as F

from pathvqa.pathvqa_vqa_metric import normalize_pathvqa_answer as norm, question_type

ROOT = Path("pathvqa/outputs/阶段一/WG")
DATA = Path("/root/autodl-tmp/dataset/pathVQA")
RUNS = {44: ROOT / "20261221_115122_7160/w3",
        **{s: ROOT / f"20261223_111249_3868/w3_90_seed{s}" for s in (45, 46)}}
WEIGHTS = "visual_selection_prefix.pt"
CONFIG = "visual_selection_prefix_config.json"
MIX = {"avg45": (0, 1, 1), "avg345": (1, 1, 1), "late345": (1, 2, 3)}


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, indent=2), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def ck(seed, epoch=5):
    p = RUNS[seed] / "checkpoints" / f"epoch_{epoch}"
    cfg = read(p / CONFIG)
    assert cfg["init_seed"] == seed and cfg["method"] == "visual_selection_prefix_p20_v1_w3"
    return p


def average(out):
    paths = [ck(44, i) for i in (3, 4, 5)]
    states = [torch.load(p / WEIGHTS, map_location="cpu", weights_only=True) for p in paths]
    assert all(s.keys() == states[0].keys() for s in states)
    for name, weights in MIX.items():
        dest = out / name / "checkpoint"
        shutil.copytree(paths[-1], dest, ignore=shutil.ignore_patterns(WEIGHTS))
        result = {}
        for key, ref in states[-1].items():
            assert all(s[key].shape == ref.shape and s[key].dtype == ref.dtype for s in states)
            v = sum(s[key].float() * w for s, w in zip(states, weights)) / sum(weights)
            assert torch.isfinite(v).all()
            result[key] = v.to(ref.dtype)
        torch.save(result, dest / WEIGHTS)
        save(dest.parent / "weights.json", dict(epochs=[3, 4, 5], weights=weights))


def setup(seed, split):
    from pathvqa.train_visual_selection_prefix import RawQuestionDataset, RawQuestionCollator, PathVQADataset
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    api = VisualSelectionPrefixInterface(str(ck(seed)), "/root/autodl-tmp/model")
    model = api.model.eval()
    model.base_model.config.use_cache = False
    for h in model._first_grad_handles:
        h.remove()
    model._first_grad_handles.clear()
    source = PathVQADataset(processor=api.processor, data_root=DATA, split=split,
                            ce_enabled=True, seed=42, deterministic_sampling=True, max_length=2048)
    ds = RawQuestionDataset(source, api.processor.tokenizer, answer_90_10=True)
    collate = RawQuestionCollator(api.processor)

    def batch(i):
        return {k: v.to(api.device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                for k, v in collate([ds[i]]).items()}
    return model, source.data, batch


def metrics(logits, target):
    first = logits[0].float()
    truth = first[target[0]]
    lp = first.log_softmax(0)
    top, ids = first.topk(2)
    other = torch.where(ids[0] == target[0], top[1], top[0])
    return dict(rank=int((first > truth).sum()) + 1, margin=float(truth - other),
                entropy=float(-(lp.exp() * lp).sum()), first=int(ids[0]), target=int(target[0]),
                p_target=float(lp[target[0]].exp()), p_top=float(lp.max().exp()),
                nll=float(F.cross_entropy(logits.float(), target)), length=len(target))


@torch.no_grad()
def s2(out, seed):
    from pathvqa.answer_supervision import PREFIX_SIZE
    model, data, batch = setup(seed, "validation")
    old = read(RUNS[seed] / "eval_validation_no_instruction/epoch_5/pathvqa_comparisons.json")
    ref = {r["question_id"]: r for r in old}
    assert len(ref) == len(data) == 6259
    start = time.monotonic()
    with (out / f"s2_{seed}.jsonl").open("x", encoding="utf8") as f:
        for i, row in enumerate(data):
            qid = row["question_id"]
            r = ref[qid]
            assert norm(row["answer"]) == r["reference"]
            x = batch(i)
            labels = x.pop("labels")[0]
            idx = labels.ne(-100).nonzero().flatten()[:-1]
            logits = model(**x).logits[0, idx + PREFIX_SIZE - 1]
            m = metrics(logits, labels[idx])
            del logits
            m.update(id=qid, correct=r["correct"], group=r["question_type"])
            print(json.dumps(m, allow_nan=False), file=f)
            if (i + 1) % 100 == 0:
                f.flush()
                print("S2", seed, i + 1, time.monotonic() - start)


def summarize(out):
    runs = [{r["id"]: r for r in map(json.loads, (out / f"s2_{s}.jsonl").read_text().splitlines())}
            for s in RUNS]
    assert all(len(r) == 6259 and r.keys() == runs[0].keys() for r in runs)
    groups = defaultdict(list)
    for q in runs[0]:
        rows = [r[q] for r in runs]
        assert len({r["target"] for r in rows}) == 1
        k = sum(r["correct"] for r in rows)
        for name in ("all", rows[0]["group"]):
            groups[f"{name}_{k}"].append(rows)
    stats = {}
    for key, qs in groups.items():
        items = [r for rows in qs for r in rows]
        stats[key] = dict(n=len(qs), first_disagree=mean(int(len({r["first"] for r in x}) > 1) for x in qs),
                          top10=mean(int(r["rank"] <= 10) for r in items),
                          top1=mean(int(r["first"] == r["target"]) for r in items),
                          **{k: median(r[k] for r in items) for k in ("nll","rank","margin","entropy","p_target")})
    save(out / "s2.json", stats)


def s5(out):
    from pathvqa.answer_supervision import answer_forward
    model, data, batch = setup(44, "train")
    freq = Counter(norm(r["answer"]) for r in data)
    pools = {g: [] for g in ("yes/no", "what_high", "what_low", "where", "rest")}
    for i, r in enumerate(data):
        t = question_type(r["question"], r["answer"])
        if t == "what":
            t = "what_high" if freq[norm(r["answer"])] >= 6 else "what_low"
        pools[t if t in pools else "rest"].append(i)
    assert min(map(len, pools.values())) >= 128
    blocks = model.trainable_parameter_groups()
    blocks.pop("layer_condition")
    blocks["gate"] = list(model.layer_gate.parameters())
    blocks["value"] = list(model.value_norms.parameters()) + list(model.value_blocks.parameters())
    params = [p for ps in blocks.values() for p in ps]
    assert {id(p) for p in params} == {id(p) for p in model.parameters() if p.requires_grad}
    history = defaultdict(list)
    samples = []
    for j in range(8):
        gradients = {}
        for group, indices in pools.items():
            model.zero_grad(set_to_none=True)
            for i in indices[j*16:(j+1)*16]:
                loss = answer_forward(model, batch(i))[0]
                (loss / 16).backward()
                samples.append([j, group, data[i]["question_id"], float(loss.detach())])
            gradients[group] = {key: torch.cat([p.grad.detach().float().flatten() if p.grad is not None
                                               else torch.zeros_like(p, dtype=torch.float32).flatten()
                                               for p in ps]) for key, ps in blocks.items()}
            gradients[group]["all"] = torch.cat(list(gradients[group].values()))
        for a, b in combinations(pools, 2):
            for key, x in gradients[a].items():
                y = gradients[b][key]
                nx, ny = float(x.norm()), float(y.norm())
                cos = float(F.cosine_similarity(x, y, dim=0, eps=1e-30)) if nx and ny else None
                history[f"{a}|{b}|{key}"].append([cos,nx,ny])
        save(out / "s5_samples.json", samples)
        save(out / "s5_raw.json", history)
        print("S5", j+1, len(samples))
    stats = {}
    for key, values in history.items():
        c = [v[0] for v in values if v[0] is not None]
        stats[key] = dict(valid=len(c), negative=sum(x < 0 for x in c), median=median(c) if c else None)
    save(out / "s5.json", stats)


if __name__ == "__main__":
    mode, folder, *args = sys.argv[1:]
    if mode == "s2":
        s2(Path(folder), int(args[0]))
    else:
        {"average": average, "summarize": summarize, "s5": s5}[mode](Path(folder))
