"""Compare four frozen Value sources on the exact F1 question pairs."""
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from diagnostics.pathvqa_question_audit import OUT as SOURCE
from diagnostics.pathvqa_value_audit import LAYERS, ROOT, bind, check, read, save, sha

OUT = ROOT / "value_sources_v1_seed44_epoch5_96"


def measure(v, p, donor):
    # The null is an isotropic zero-sum weight difference of the same L2 norm.
    n, dim = v.shape
    check(n == p.shape[1] and n > 1, "Value / probability grid mismatch")
    x = v - v.mean(0)
    gram = x @ x.T if n <= dim else x.T @ x
    energy = x.square().sum()
    unit = F.normalize(v, dim=1)
    geom = dict(positions=n, width=dim, spatial_rms=float((energy/(n*dim)).sqrt()),
                participation_rank=float(energy.square()/gram.square().sum().clamp_min(1e-20)),
                mean_pair_cos=float((unit.sum(0).square().sum()-unit.square().sum())/(n*(n-1))))
    z = p @ v
    delta = z - z[donor]
    distance = delta.norm(dim=1)
    expected = (p-p[donor]).norm(dim=1)*(energy/(n-1)).sqrt()
    metrics = dict(cos=F.cosine_similarity(z, z[donor]), delta_l2=distance,
                   relative=distance/z.norm(dim=1).clamp_min(1e-12),
                   spatial_fraction=distance/(energy/n).sqrt().clamp_min(1e-12),
                   gain=distance/expected.clamp_min(1e-12))
    return geom, metrics, delta


def compare(rows, features, deep):
    ids = {r["question_id"]:i for i,r in enumerate(rows)}
    check(len(ids) == len(rows), "duplicate question id")
    device = features["value"].device
    donor = torch.tensor([ids[r["donor_id"]] for r in rows], device=device)
    result = dict(ids=list(ids), donors=[r["donor_id"] for r in rows], layers={})
    for l in LAYERS:
        p, a = [torch.tensor([r["maps"][tag+str(l)] for r in rows], device=device,
                             dtype=torch.float32) for tag in ("patch","map")]
        torch.testing.assert_close(p.reshape(len(rows),-1,4).sum(-1), a, atol=1e-5, rtol=1e-4)
        for probs in (p,a):
            check(bool((probs >= 0).all()), "negative probability")
            torch.testing.assert_close(probs.sum(1), torch.ones_like(probs[:,0]), atol=1e-5, rtol=0)
            probs.div_(probs.sum(1,keepdim=True))
        x = features[l].to(device=device,dtype=torch.float32)
        data = result["layers"][str(l)] = {}
        for name, v, weights in (("final",features["value"],a), ("deepstack",deep[l],a),
                                 ("patch",x,p), ("centered_patch",x-x.mean(0),p)):
            geom, metrics, delta = measure(v.to(device=device,dtype=torch.float32), weights, donor)
            if name == "patch":
                raw_delta = delta
            if name == "centered_patch":
                error = (delta-raw_delta).norm(dim=1).max()
                geom["delta_error"] = float(error)
                check(float(error) < 1e-4*(1+float(x.norm(dim=1).mean())), "centering identity")
                # Project the same map to be uniform within each 2x2 cell.
                coarse = a @ x.reshape(-1,4,x.shape[1]).mean(1)
                within = delta - (coarse-coarse[donor])
                metrics["within_cell_relative"] = within.norm(dim=1)/delta.norm(dim=1).clamp_min(1e-12)
            data[name] = dict(geometry=geom, pairs={k:v.tolist() for k,v in metrics.items()})
    return result


@torch.inference_mode()
def capture(interface, image, rows, analyze=compare):
    from pathvqa.pathvqa_official_eval import build_prompt
    model = interface.model
    visual = model.base_model.model.visual
    check(not model._active and tuple(visual.deepstack_visual_indexes) == LAYERS
          and len(visual.deepstack_merger_list) == 3, "unexpected visual configuration")
    q = rows[0]["question"]
    inputs = interface.prepare_inputs(image, build_prompt(q,None), question=q)
    grid = inputs["image_grid_thw"].to(interface.device)
    check(all(r["grid"] == grid.flatten().tolist() for r in rows), "grid changed")
    deep, handles = {}, []
    model._active = True
    model._features = {}
    try:
        model._expected_visual_segments = int(grid[:,0].sum())
        model._expected_visual_patches = int(grid.prod(dim=1).sum())
        for l, merger in zip(LAYERS, visual.deepstack_merger_list):
            def hook(module, args, output, layer=l):
                deep[layer] = output
            handles.append(merger.register_forward_hook(hook))
        visual(inputs["pixel_values"].to(interface.device, dtype=torch.bfloat16), grid_thw=grid)
        features = model._features
        # Replay one question per image to check prompt injection and map registration.
        u, valid = model._question_embeddings(inputs["question_source_ids"],inputs["question_source_mask"])
        probe = {}
        model._condition(u, valid, grid, probe=probe)
        for l in LAYERS:
            check(deep[l].shape == features["value"].shape and deep[l].shape[1] == 2560
                  and features[l].shape[1] == 1024, "unexpected feature dimensions")
            torch.testing.assert_close(probe[f"map{l}"][0].flatten(),
                                       torch.tensor(rows[0]["maps"][f"map{l}"]), atol=1e-5, rtol=1e-4)
        return analyze(rows, features, deep)
    finally:
        for h in handles:
            h.remove()
        model._features = {}
        model._active = False


def summarize(groups):
    result = {}
    for l, sources in groups[0]["layers"].items():
        result[l] = {}
        for name in sources:
            items = [g["layers"][l][name] for g in groups]
            geom = {k:float(np.median([item["geometry"][k] for item in items]))
                    for k in items[0]["geometry"]}
            pairs = {k:float(np.median(np.concatenate([item["pairs"][k] for item in items])))
                     for k in items[0]["pairs"]}
            result[l][name] = dict(image_medians=geom, pair_medians=pairs)
    return result


def run_audit(out, label, analyze, aggregate):
    from pathvqa.data_pipeline import PathVQAParquetStore
    from pathvqa.pathvqa_official_eval import image_fingerprint
    from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
    source = read(SOURCE/"binding.json")
    batches = source["batches"]
    info = bind("v1")
    check(info == source["run"] and len(batches) == 96 and sum(map(len,batches.values())) == 673
          and read(SOURCE/"summary.json")["overall"]["n"] == 673, "F1 binding mismatch")
    binding = dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                   source=sha(SOURCE/"binding.json"),run=info,
                   maps={k:sha(SOURCE/(k+".json")) for k in batches})
    meta = out/"binding.json"
    if meta.exists():
        check(read(meta) == binding, "resume binding changed")
    else:
        save(meta,binding)
    entries = read(Path(info["comparisons"]))
    store = PathVQAParquetStore("/root/autodl-tmp/dataset/pathVQA","validation")
    groups, interface = [], None
    for n,(key,pairs) in enumerate(batches.items(),1):
        rows = read(SOURCE/(key+".json"))
        check(len(rows) == len(pairs), "missing pairs")
        for r,(i,j) in zip(rows,pairs):
            check(r["question_id"] == entries[i]["question_id"] == store.samples[i]["question_id"]
                  and r["question"] == entries[i]["question"] and r["donor_id"] == entries[j]["question_id"]
                  and r["image_id"] == entries[i]["image_id"] == entries[j]["image_id"] == key, "pair mismatch")
        path = out/(key+".json")
        if not path.exists():
            if interface is None:
                interface = VisualSelectionPrefixInterface(info["checkpoint"],info["model"])
            image = store.load_image(store.samples[pairs[0][0]])
            try:
                check(image_fingerprint(image) == key, "image mismatch")
                save(path,capture(interface,image,rows,analyze))
            finally:
                image.close()
        group = read(path)
        check(group["ids"] == [r["question_id"] for r in rows] and
              group["donors"] == [r["donor_id"] for r in rows], "resume mismatch")
        groups.append(group)
        print(f"[{label}] {n}/96")
    result = aggregate(groups)
    save(out/"summary.json",result)
    for l,sources in result.items():
        for name,stats in sources.items():
            print(l,name,"rank",stats["image_medians"]["participation_rank"],stats["pair_medians"])
    print(f"[{label}_DONE]",out.resolve())


def main():
    run_audit(OUT, "VALUE_SOURCES", compare, summarize)


if __name__ == "__main__":
    main()
