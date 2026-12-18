"""Patch spectrum, outlier controls and fixed-map readout on the F1 sample."""
import math

import torch
import torch.nn.functional as F

from diagnostics.pathvqa_value_sources import LAYERS, ROOT, check, measure, run_audit, summarize

OUT = ROOT / "patch_norm_v1_seed44_epoch5_96"
EPS = 1e-6


def rank_after_centering(v):
    x = v - v.mean(0)
    gram = x.T @ x if len(x) >= x.shape[1] else x @ x.T
    return float(x.square().sum().square()/gram.square().sum().clamp_min(1e-24))


def spectrum(v, vectors=False):
    x = v-v.mean(0)
    gram = x.T @ x if len(x) >= x.shape[1] else x @ x.T
    if vectors:
        eig, basis = torch.linalg.eigh(gram)
        pc = basis[:, -1]
        if len(x) < x.shape[1]:
            pc = F.normalize(x.T @ pc, dim=0)
    else:
        eig, pc = torch.linalg.eigvalsh(gram), None
    eig = eig.flip(0).clamp_min(0)
    fractions = eig/eig.sum().clamp_min(1e-24)
    return {f"pc{k}_cumulative":float(fractions[:k].sum()) for k in (1,2,5,10)}, pc


def outliers(v, pc, p, donor):
    n, d = v.shape
    x = v-v.mean(0)
    norms = v.norm(dim=1)
    scores = x @ pc
    k = max(1, math.ceil(n*.01))
    order = norms.argsort(descending=True)
    top = order[:k]
    energy = x.square().sum().clamp_min(1e-24)
    channel_energy = x.square().sum(0)
    channels = channel_energy.argsort(descending=True)
    random_order = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    pc_energy = scores.square().sum().clamp_min(1e-24)
    avg = v.mean(0)
    diag = dict(
        top_norm_energy=float(x[top].square().sum()/energy),
        top_norm_pc1_share=float(scores[top].square().sum()/pc_energy),
        top_pc1_share=float(scores.square().topk(k).values.sum()/pc_energy),
        peak_pc1_share=float(scores.square().max()/pc_energy),
        pc1_mean_alignment=float(F.cosine_similarity(pc,avg,dim=0).abs()),
        max_channel_share=float(channel_energy.max()/energy),
        top10_channel_share=float(channel_energy[channels[:10]].sum()/energy),
        rank_drop_max=rank_after_centering(v[order[1:]]),
        rank_drop_top1pct=rank_after_centering(v[order[k:]]),
        rank_drop_random=rank_after_centering(v[random_order[k:]]),
        rank_drop_peak_channel=rank_after_centering(v[:,channels[1:]]),
        rank_drop_top1pct_channels=rank_after_centering(v[:,channels[math.ceil(.01*d):]]),
    )
    diff = p-p[donor]
    delta = diff @ x
    pairs = dict(top_norm_attention=p[:,top].sum(1),
                 pc1_delta_fraction=(diff @ scores).square()/delta.square().sum(1).clamp_min(1e-24))
    detail = dict(pc1=pc.tolist(), high_norm_indices=top.tolist(),
                  high_variance_channels=channels[:10].tolist(),
                  peak_pc1_index=int(scores.abs().argmax()))
    return diag, pairs, detail


def analyze_layer(v, p, donor):
    # CPU float64 for spectra and readouts, including the nearly rank-one case.
    v, p = v.cpu().double(), p.cpu().double()
    check(len(v) == p.shape[1] and len(v)>2 and bool((p>=0).all()), "bad patch geometry")
    torch.testing.assert_close(p.sum(1),torch.ones(len(p),dtype=p.dtype),atol=1e-5,rtol=0)
    p = p/p.sum(1,keepdim=True)
    raw_spec, pc = spectrum(v,True)
    diag, aux, detail = outliers(v,pc,p,donor)
    # Subtract the spatially centered PC1 contribution, preserving the image mean.
    projected = v - ((v-v.mean(0)) @ pc)[:,None]*pc
    variants = dict(raw=v, layernorm=F.layer_norm(v,(v.shape[1],),eps=EPS),
                    l2=F.normalize(v,dim=1), rmsnorm=v*torch.rsqrt(v.square().mean(1,keepdim=True)+EPS),
                    remove_pc1=projected)
    result = {}
    for name,y in variants.items():
        geom, metrics, _ = measure(y,p,donor)
        geom.update(raw_spec if name=="raw" else spectrum(y)[0])
        norm = y.norm(dim=1)
        geom.update(norm_max=float(norm.max()),norm_median=float(torch.quantile(norm,.5)),
                    norm_max_over_median=float(norm.max()/torch.quantile(norm,.5).clamp_min(1e-12)))
        if name=="raw":
            geom.update(diag)
            metrics.update(aux)
        result[name] = dict(geometry=geom,pairs={k:t.tolist() for k,t in metrics.items()})
    return result,detail


def analyze(rows, features, deep):
    ids = {r["question_id"]:i for i,r in enumerate(rows)}
    check(len(ids)==len(rows), "duplicate question id")
    donors = [r["donor_id"] for r in rows]
    donor = torch.tensor([ids[j] for j in donors])
    group = dict(ids=list(ids),donors=donors,grid=rows[0]["grid"],layers={},details={})
    for l in LAYERS:
        p = torch.tensor([r["maps"][f"patch{l}"] for r in rows],dtype=torch.float64)
        a = torch.tensor([r["maps"][f"map{l}"] for r in rows],dtype=torch.float64)
        torch.testing.assert_close(p.reshape(len(rows),-1,4).sum(2),a,atol=1e-5,rtol=1e-4)
        group["layers"][str(l)],group["details"][str(l)] = analyze_layer(features[l],p,donor)
    return group


def aggregate(groups):
    result = summarize(groups)
    for l in result:
        axes = torch.tensor([g["details"][l]["pc1"] for g in groups],dtype=torch.float64)
        i,j = torch.triu_indices(len(groups),len(groups),offset=1)
        result[l]["raw"]["cross_image_abs_pc1_cos_median"] = float(torch.quantile((axes@axes.T)[i,j].abs(),.5))
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    run_audit(OUT,"PATCH_NORM",analyze,aggregate)
