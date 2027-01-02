"""Matched five-epoch V1 training ablations, with exact parent initialization."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from slake.visual_selection_offset import _Visual18Block
from slake.visual_selection_prefix import (
    CONFIG_NAME, WEIGHTS_NAME, EXPECTED_GROUP_COUNTS, SINGLE17_REMOVED, VisualSelectionPrefixModel, WG_CONFIG,
)

EXPECTED_TOTALS = {"c_static": 69_632, "c_qmap": 1_815_811, "c_no_visual": 1_846_531,
                   "c_image_only":1_470_339, "c_gate": 1_864_579, "v18_private": 1_901_827}
READ_EXTRA = {"r1": 24_768, "r2": 264_192, "r3a": 350_208, "r3b": 448_512}
EXPECTED_TOTALS.update({k: EXPECTED_TOTALS["c_qmap"] + n for k, n in READ_EXTRA.items()})
W3_ABLATIONS = ("c_qmap", "c_gate", "c_image_only", "c_no_visual", "v18_private", *READ_EXTRA)


class TokenRead(nn.Module):
    """Match each pre-merger patch to raw question tokens before spatial pooling."""
    def __init__(self, mode):
        super().__init__()
        self.visual = nn.Linear(1024, 32, bias=False)
        self.text = nn.Linear(2560, 32, bias=False)
        self.up = nn.Linear(32, 64, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, patches, words, valid, prob):
        norm = torch.nn.functional.layer_norm
        v = norm(self.visual(patches.float()), (32,))
        t = norm(self.text(words.float()), (32,))
        scores = (v @ t.T) / (32 ** 0.5)
        context = scores.masked_fill(~valid[None, :], -torch.inf).softmax(-1) @ t
        if hasattr(self, "matrix"):
            matrix = self.matrix(context).view(-1, 32, 32).tanh()
            joint = torch.bmm(matrix, v.unsqueeze(-1)).squeeze(-1) / (32 ** 0.5)
        else:
            joint = v * context.tanh()
        return self.up(prob @ torch.nn.functional.gelu(joint))


class QuestionRead(nn.Module):
    """Modulate projected channels (R1) or add a rank-32 conditional read (R2)."""
    def __init__(self, mode):
        super().__init__()
        if mode == "r1":
            self.gate = nn.Linear(128, 64)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        elif mode == "r2":
            self.down = nn.Linear(2560, 32, bias=False)
            self.gate = nn.Linear(128, 32, bias=False)
            self.up = nn.Linear(32, 64, bias=False)
            nn.init.zeros_(self.up.weight)
        else:
            raise ValueError(mode)

    def forward(self, normalized, question, projected):
        gate = self.gate(question).tanh()
        if hasattr(self, "up"):
            return projected + self.up(self.down(normalized) * gate)
        return projected * (1 + 0.5 * gate)



QUESTION_MODULES = ("text_projection", "question_depthwise", "question_pointwise", "question_norm", "question_pool")
DYNAMIC_MODULES = (
    "text_projection", "question_depthwise", "question_pointwise", "question_norm",
    "question_pool", "query_heads", "key_norms", "key_heads", "layer_gate",
    "value_norms", "value_blocks", "prefix_output",
)


class SharedMapQuery(nn.Module):
    """A single FP32 vector per layer; batch size is the only input dependency."""

    def __init__(self, original_bias):
        super().__init__()
        self.query = nn.Parameter(original_bias.detach().float().clone())

    def forward(self, u):
        return self.query.unsqueeze(0).expand(u.shape[0], -1)


class V1AblationModel(VisualSelectionPrefixModel):
    ablation_mode = ""

    def __init__(self, base_model, init_seed=44):
        self._ablation_ready = False
        super().__init__(base_model, init_seed=init_seed)
        reference = {n: p.detach().cpu().clone() for n, p in self.named_parameters()
                     if p.requires_grad}
        rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if self.p20.is_cuda else []
        if self.ablation_mode == "c_static":
            for name in DYNAMIC_MODULES:
                delattr(self, name)
        elif self.ablation_mode == "c_gate":
            self.layer_gate = SharedLayerLogits(self.layer_gate.bias)
        elif self.ablation_mode in ("c_qmap", "c_image_only", *READ_EXTRA):
            self.query_heads = nn.ModuleList(SharedMapQuery(head.bias) for head in self.query_heads)
            if self.ablation_mode in READ_EXTRA:
                with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                    self.patch_read = self.ablation_mode in ("r3a", "r3b")
                    read_cls = TokenRead if self.patch_read else QuestionRead
                    self.question_reads = nn.ModuleList(
                        read_cls(self.ablation_mode) for _ in range(3)
                    )
                    # Draw all shared parameters before the R3-B-only matrices.
                    if self.ablation_mode == "r3b":
                        for head in self.question_reads:
                            head.matrix = nn.Linear(32, 32 * 32, bias=False)
                    self.question_reads.to(device=self.p20.device, dtype=torch.float32)
            if self.ablation_mode == "c_image_only":
                self.layer_gate = SharedLayerLogits(self.layer_gate.bias)
                for name in QUESTION_MODULES:
                    delattr(self,name)
        elif self.ablation_mode == "v18_private":
            # Keep block 17 and the entire parent initialization bit-identical.
            generator = torch.Generator(device="cpu").manual_seed(self.init_seed + 51117)
            def prompts(rows):
                return nn.ParameterList([
                    nn.Parameter((torch.randn(rows, 1024, generator=generator) * 0.02).to(self.p20.device))
                    for _ in (5, 11)
                ])
            self.visual_deep_low_prompts = prompts(8)
            self.visual_deep_high_prompts = prompts(10)
        elif self.ablation_mode == "c_no_visual":
            del self.visual_s8
            del self.visual_av10
            self.skip_visual_prompt = True
        else:
            raise ValueError(f"Unknown V1 ablation: {self.ablation_mode}")
        if not torch.equal(rng, torch.random.get_rng_state()):
            raise RuntimeError("Ablation transformation consumed global CPU RNG")
        if cuda_rng and any(not torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all())):
            raise RuntimeError("Ablation transformation consumed global CUDA RNG")
        actual = {n: p for n, p in self.named_parameters() if p.requires_grad}
        shared = set(reference) & set(actual)
        mismatches = [n for n in shared if not torch.equal(reference[n], actual[n].detach().cpu())]
        if mismatches:
            raise RuntimeError(f"Shared V1 initial tensors changed: {mismatches}")
        self.initialization_audit = {
            "reference": "exact_same_seed_parent_V1_before_deletion_or_replacement",
            "equal": True, "shared_tensor_count": len(shared),
            "removed_tensors": sorted(set(reference) - set(actual)),
            "added_tensors": sorted(set(actual) - set(reference)),
            "global_rng_unchanged": True,
            "query_initialization": (
                "original_Linear128_bias_clone_Uniform(-1/sqrt(128),1/sqrt(128)); original_query_at_u_zero"
                if self.ablation_mode in ("c_qmap","c_image_only", *READ_EXTRA) else None
            ),
            "query_vectors": (
                [head.query.detach().cpu().tolist() for head in self.query_heads]
                if self.ablation_mode in ("c_qmap","c_image_only", *READ_EXTRA) else None
            ),
        }
        if self.ablation_mode in ("c_image_only", "c_gate"):
            self.initialization_audit["layer_logits_initialization"] = "same_seed_parent_layer_gate_bias_clone"
            self.initialization_audit["layer_logits"] = self.layer_gate.logits.detach().cpu().tolist()
        for handle in self._first_grad_handles:
            handle.remove()
        self._first_grad_handles = []
        self.first_backward_gradients = {}
        self._install_first_backward_hooks()
        self._ablation_ready = True
        self._audit_parameters()

    @property
    def method_name(self):
        suffix = "_w3" if hasattr(self, "wg_variant") else ""
        if getattr(self, "single17", False):
            suffix += "_single17"
        return "visual_selection_prefix_" + self.ablation_mode + suffix

    def install_wg(self, variant):
        if variant != "w3" or self.ablation_mode not in W3_ABLATIONS or hasattr(self, "wg_variant"):
            raise ValueError("Unsupported WG ablation")
        # W3 only changes the inherited prefix projection at forward time.
        self.wg_variant = variant
        self._audit_parameters()

    def trainable_parameter_groups(self):
        if not self._ablation_ready:
            return VisualSelectionPrefixModel.trainable_parameter_groups(self)
        if self.ablation_mode == "c_static":
            return {"p20": [self.p20], "visual_s8": [self.visual_s8],
                    "visual_av10": [self.visual_av10]}
        # Parent grouping refers to Visual18 explicitly; build the retained
        # dynamic partition without placeholder visual parameters.
        groups = {
            "p20": [self.p20],
            "maps": list(self.query_heads.parameters()) + list(self.key_norms.parameters())
            + list(self.key_heads.parameters()),
            "layer_condition": list(self.layer_gate.parameters()) + list(self.value_norms.parameters())
            + list(self.value_blocks.parameters()),
            "prefix_output": list(self.prefix_output.parameters()),
        }
        if self.ablation_mode in READ_EXTRA:
            groups["question_reads"] = list(self.question_reads.parameters())
        if self.ablation_mode != "c_image_only":
            groups["question_context"] = [p for name in QUESTION_MODULES for p in getattr(self,name).parameters()]
        if self.ablation_mode != "c_no_visual":
            groups.update(visual_s8=[self.visual_s8], visual_av10=[self.visual_av10])
        if self.ablation_mode == "v18_private":
            groups["visual_s8"].extend(self.visual_deep_low_prompts)
            groups["visual_av10"].extend(self.visual_deep_high_prompts)
        return groups

    def _audit_parameters(self):
        if not self._ablation_ready:
            return VisualSelectionPrefixModel._audit_parameters(self)
        groups = self.trainable_parameter_groups()
        grouped = [p for values in groups.values() for p in values]
        active = [p for p in self.parameters() if p.requires_grad]
        if len(grouped) != len({id(p) for p in grouped}) or {id(p) for p in grouped} != {id(p) for p in active}:
            raise RuntimeError("Ablation optimizer partition is not complete and unique")
        expected = dict(EXPECTED_GROUP_COUNTS)
        if self.ablation_mode == "c_static":
            expected = {k: expected[k] for k in ("p20", "visual_s8", "visual_av10")}
        elif self.ablation_mode == "c_gate":
            expected["layer_condition"] -= 384
        elif self.ablation_mode == "c_no_visual":
            expected.pop("visual_s8")
            expected.pop("visual_av10")
        elif self.ablation_mode == "v18_private":
            expected["visual_s8"] *= 3
            expected["visual_av10"] *= 3
        else:
            expected["maps"] = 399_744
            if self.ablation_mode in READ_EXTRA:
                expected["question_reads"] = READ_EXTRA[self.ablation_mode]
            if self.ablation_mode == "c_image_only":
                expected.pop("question_context")
                expected["layer_condition"] -= 384
        total = EXPECTED_TOTALS[self.ablation_mode]
        if getattr(self, "single17", False):
            expected["maps"] -= SINGLE17_REMOVED
            total -= SINGLE17_REMOVED
        counts = {k: sum(p.numel() for p in values) for k, values in groups.items()}
        if counts != expected or sum(counts.values()) != total:
            raise RuntimeError(f"Ablation parameter mismatch: {counts} expected={expected}")
        if any(p.requires_grad for p in self.base_model.parameters()):
            raise RuntimeError("Ablation backbone must be frozen")
        print(f"[V1_ABLATION_PARAMETERS] mode={self.ablation_mode} counts={counts} total={sum(counts.values())}")
        return counts

    def _condition(self, question, valid, grid, probe=None):
        if self.ablation_mode == "c_static" and self._ablation_ready:
            return question.new_zeros((question.shape[0], 192)), {}
        return super()._condition(question, valid, grid, probe=probe)

    def _question_summary(self, question, valid):
        if self.ablation_mode == "c_image_only" and self._ablation_ready:
            return question.new_zeros((question.shape[0],128))
        return super()._question_summary(question,valid)

    def _prefix_shift(self, condition):
        if self.ablation_mode == "c_static" and self._ablation_ready:
            return condition.new_zeros((condition.shape[0], 2560))
        return super()._prefix_shift(condition)

    def save_v1(self, output_dir):
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        config = {"method": self.method_name, "init_seed": self.init_seed,
                  "ablation_mode": self.ablation_mode, "layers": list(self.selection_layers),
                  "prefix_tokens": 20, "visual_tokens": [] if self.ablation_mode == "c_no_visual" else [8, 10],
                  "trainable_parameters": self._audit_parameters(),
                  "initialization_audit": self.initialization_audit}
        if hasattr(self, "wg_variant"):
            config.update(wg_variant=self.wg_variant, wg_config=WG_CONFIG[self.wg_variant])
        if getattr(self, "single17", False):
            config.update(single17=True, output_branches=3, visual_prompt_layers=[17])
        if self.ablation_mode == "v18_private":
            config.update(visual_prompt_layers=[5, 11, 17], visual_tokens_per_layer=[8, 10],
                          visual_prompt_sharing=False, extra_prompt_seed=self.init_seed + 51117)
        (path / CONFIG_NAME).write_text(json.dumps(config, indent=2), encoding="utf-8")
        torch.save({n: p.detach().cpu() for n, p in self.named_parameters() if p.requires_grad}, path / WEIGHTS_NAME)

    def load_v1(self, checkpoint_dir):
        path = Path(checkpoint_dir)
        config = json.loads((path / CONFIG_NAME).read_text(encoding="utf-8"))
        if (config["method"] != self.method_name or config["init_seed"] != self.init_seed
                or config["layers"] != list(self.selection_layers)):
            raise ValueError("V1 ablation checkpoint identity mismatch")
        state = torch.load(path / WEIGHTS_NAME, map_location="cpu", weights_only=True)
        parameters = {n: p for n, p in self.named_parameters() if p.requires_grad}
        if set(state) != set(parameters):
            raise ValueError("Ablation checkpoint parameter set mismatch")
        for name, parameter in parameters.items():
            if state[name].shape != parameter.shape:
                raise ValueError(f"Ablation checkpoint shape mismatch: {name}")
            with torch.no_grad():
                parameter.copy_(state[name].to(parameter.device))


class V1StaticModel(V1AblationModel):
    ablation_mode = "c_static"


class V1QMapModel(V1AblationModel):
    ablation_mode = "c_qmap"


class V1NoVisualModel(V1AblationModel):
    ablation_mode = "c_no_visual"


class W3PrivateVisualModel(V1AblationModel):
    ablation_mode = "v18_private"

    def _install_capture_hooks(self):
        # Capture on the wrapper output, after each segment has been stripped.
        blocks = self.base_model.model.visual.blocks
        for slot, layer in enumerate((5, 11)):
            blocks[layer] = _Visual18Block(blocks[layer], self, prompt_slot=slot)
        super()._install_capture_hooks()


class SharedLayerLogits(nn.Module):
    def __init__(self, original_bias):
        super().__init__()
        self.logits = nn.Parameter(original_bias.detach().float().clone())

    def forward(self,u):
        return self.logits.unsqueeze(0).expand(u.shape[0],-1)


class V1GateModel(V1AblationModel):
    ablation_mode = "c_gate"

    def install_single17(self):
        if self.method_name != "visual_selection_prefix_c_gate_w3":
            raise ValueError("Single17 with shared gate requires plain W3 C-gate")
        self._retain_single17_reader()


class V1ImageOnlyModel(V1AblationModel):
    ablation_mode = "c_image_only"


class R1Model(V1AblationModel):
    ablation_mode = "r1"


class R2Model(V1AblationModel):
    ablation_mode = "r2"


class R3AModel(V1AblationModel):
    ablation_mode = "r3a"


class R3BModel(V1AblationModel):
    ablation_mode = "r3b"


ABLATION_CLASSES = {cls.ablation_mode: cls for cls in (
    V1StaticModel, V1QMapModel, V1NoVisualModel, V1ImageOnlyModel, V1GateModel, R1Model, R2Model,
    R3AModel, R3BModel, W3PrivateVisualModel)}
