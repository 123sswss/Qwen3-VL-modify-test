"""PathVQA D-series. Install only after the common V1 initialization audit."""
import torch
from torch import nn
from torch.nn import functional as F

from slake.visual_selection_offset import LAYERS, OUTPUT_INIT_STD


TOTALS = {"d1": 1_864_963, "d2": 1_877_475, "d3": 1_831_683}
METHODS = {f"visual_selection_prefix_p20_v1_{name}": name for name in TOTALS}


class SharedRead(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.shared = nn.Linear(2560, 96 if variant == "d1" else 160, bias=False)
        if variant == "d1":
            self.private = nn.ModuleList(nn.Linear(2560, 32, bias=False) for _ in LAYERS)
        else:
            self.private = nn.ModuleList(nn.Sequential(
                nn.Linear(2560, 16, bias=False), nn.Linear(16, 160, bias=False)
            ) for _ in LAYERS)
            for branch in self.private:
                nn.init.zeros_(branch[1].weight)

    def forward(self, summaries, beta, diagnostics):
        shared = self.shared(torch.stack(summaries, dim=1))
        private = torch.stack([m(x) for m, x in zip(self.private, summaries)], dim=1)
        weights = beta.unsqueeze(-1)
        if self.variant == "d1":
            common = (F.relu(shared) * weights).sum(1)
            local = (F.relu(private) * weights).flatten(1)
            return torch.cat((common, local), dim=-1)
        with torch.no_grad():
            ratio = private.float().norm(dim=-1) / shared.float().norm(dim=-1).clamp_min(1e-8)
            for i, layer in enumerate(LAYERS):
                diagnostics[f"layer{layer}_residual_ratio"] = ratio[:, i].mean()
        return (F.relu(shared + private) * weights).sum(1)


def install_head(model, variant):
    if model.method_name != "visual_selection_prefix_p20_v1" or variant not in TOTALS:
        raise ValueError("D heads require unmodified split18 V1")
    device = model.p20.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(model.init_seed)
        if variant == "d2":
            model.interaction = nn.Sequential(nn.Linear(192, 32), nn.GELU(), nn.Linear(32, 192))
            nn.init.zeros_(model.interaction[2].weight)
            nn.init.zeros_(model.interaction[2].bias)
            model.interaction.to(device=device, dtype=torch.float32)
        else:
            model.value_blocks = SharedRead(variant).to(device=device, dtype=torch.float32)
            if variant == "d3":
                model.prefix_output = nn.Linear(160, 2560)
                nn.init.normal_(model.prefix_output.weight, std=OUTPUT_INIT_STD)
                nn.init.zeros_(model.prefix_output.bias)
                model.prefix_output.to(device=device, dtype=torch.float32)
    model.write_head = variant
    model.method_name += "_" + variant
    for handle in model._first_grad_handles:
        handle.remove()
    model._first_grad_handles.clear()
    model._install_first_backward_hooks()
    model._audit_parameters()


def write_shift(model, condition):
    if model.write_head == "d2":
        h = F.relu(condition)
        delta = model.interaction(h)
        model._prefix_shift_debug = {"interaction_rms": delta.detach().float().square().mean().sqrt()}
        return model.prefix_output(h + delta)
    if model.write_head == "d1":
        with torch.no_grad():
            a, b = condition.split(96, dim=-1)
            u, v = model.prefix_output.weight.split(96, dim=1)
            left, right = F.linear(a, u).float(), F.linear(b, v).float()
            model._prefix_shift_debug = {
                "shared_output_norm": left.norm(dim=-1).mean(),
                "private_output_norm": right.norm(dim=-1).mean(),
                "shared_private_cosine": F.cosine_similarity(left, right).mean(),
            }
    return model.prefix_output(condition)
