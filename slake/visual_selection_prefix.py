"""V1: V0 visual selection conditions the existing P20, not question tokens."""

from __future__ import annotations

import inspect
from copy import deepcopy
import json
import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch
from torch import nn
from slake.visual_selection_write_heads import TOTALS, write_shift, install_head

from slake.visual_selection_offset import (
    BLOCK_WIDTH, LAYERS, OUTPUT_INIT_STD, QUESTION_WIDTH,
    VisualSelectionOffsetModel, _Visual18Block,
)


CONFIG_NAME = "visual_selection_prefix_config.json"
WEIGHTS_NAME = "visual_selection_prefix.pt"
EXPECTED_TRAINABLE = 1_864_963
W3_WIDTH_TOTALS = {32: 1_373_443, 128: 2_848_003, 512: 8_746_243}
# Question summary width, text groups, trainable budget. Spatial Q/K stay 128-wide.
W3_SCREENS = {
    "h4_64": (64, (6, 8, 6), 1_663_555),
    "h4_256": (256, (6, 8, 6), 2_292_355),
    "h2_p10": (128, (3, 4, 3), 1_839_363),
    "h2_p30": (128, (9, 12, 9), 1_890_563),
    "h2_p40": (128, (12, 16, 12), 1_916_163),
    "h2_p50": (128, (15, 20, 15), 1_941_763),
    "h3_v9": (128, (6, 8, 6), 1_855_747),
    "h3_v36": (128, (6, 8, 6), 1_883_395),
}
H3_VISUAL_SIZES = {"h3_v9": (4, 5), "h3_v36": (16, 20)}
SINGLE17_REMOVED = 2 * (128 * 129 + 1024 * 128 + 2 * 1024)
W3_READ_LAYOUTS = {"7_15_23": (7, 15, 23), "11_11_11": (11, 11, 11), "5_5_5": (5, 5, 5)}
SPATIAL_EXTRA = {"e": 3 * 128, "d": 3 * (2 * 128 * 32 + 32 + 32)}
WG_TOTALS = {"w3": EXPECTED_TRAINABLE, "w3f": EXPECTED_TRAINABLE,
             "g1": EXPECTED_TRAINABLE, "g2": EXPECTED_TRAINABLE + 128}
WG_METHODS = {f"visual_selection_prefix_p20_v1_{k}": k for k in WG_TOTALS}
WG_CONFIG = {"w3": {"groups": [6,8,6], "scale": 0.5}, "g1": {"gate_gradient": 0.25},
             "w3f": {"groups": [6,8,6], "scale": 0.5, "detach_residual": True},
             "g2": {"gate_pool_init": "copy_question_pool"}}
VALUE_TOTALS = {"e0a": EXPECTED_TRAINABLE, "e0b": TOTALS["d2"], "e4b": 1_560_835}
VALUE_METHODS = {f"visual_selection_prefix_p20_v1_{k}": k for k in VALUE_TOTALS}
COSINE_QK_METHOD = "visual_selection_prefix_p20_v1_cosine_qk"
INITIAL_LOGIT_SCALE = math.sqrt(QUESTION_WIDTH)
MAX_LOGIT_SCALE = 100.0
EXPECTED_GROUP_COUNTS = {
    "p20": 51_200, "visual_s8": 8_192, "visual_av10": 10_240,
    "question_context": 345_088, "maps": 448_896,
    "layer_condition": 507_267, "prefix_output": 494_080,
}


class VisualSelectionPrefixModel(nn.Module):
    """Frozen Qwen3-VL, native Visual18, and one shared conditional P20 shift."""
    method_name = "visual_selection_prefix_p20_v1"
    selection_layers = LAYERS
    w3_block_width = BLOCK_WIDTH
    question_width = QUESTION_WIDTH
    prefix_tokens = 20
    w3_screen = None

    # Reuse the audited V0 selection algorithm verbatim; neither V0's offset
    # modules nor its write-to-question path are instantiated by this class.
    _install_capture_hooks = VisualSelectionOffsetModel._install_capture_hooks
    _install_first_backward_hooks = VisualSelectionOffsetModel._install_first_backward_hooks
    _question_embeddings = VisualSelectionOffsetModel._question_embeddings
    _question_tokens = VisualSelectionOffsetModel._question_tokens
    _token_map = staticmethod(VisualSelectionOffsetModel._token_map)
    _question_summary = VisualSelectionOffsetModel._question_summary
    _condition = VisualSelectionOffsetModel._condition

    def __init__(self, base_model: nn.Module, init_seed: int = 44, *, cosine_qk: bool = False,
                 w3_read_layout: str | None = None) -> None:
        super().__init__()
        self.base_model = base_model
        self.init_seed = int(init_seed)
        for parameter in base_model.parameters():
            parameter.requires_grad_(False)
        embedding = base_model.get_input_embeddings().weight
        visual = base_model.model.visual
        if w3_read_layout is not None:
            if len(visual.blocks) != 24 or cosine_qk or w3_read_layout not in W3_READ_LAYOUTS:
                raise ValueError("Invalid W3 read layout or visual backbone")
            # Choose capture sites before hooks are registered. ViT prompts stay at 17.
            self.w3_read_layout = w3_read_layout
            self.selection_layers = W3_READ_LAYOUTS[w3_read_layout]
        if embedding.shape[1] != 2560 or visual.config.hidden_size != 1024:
            raise ValueError("V1 requires text width 2560 and visual width 1024")
        if len(visual.blocks) <= 17 or int(visual.spatial_merge_size) != 2:
            raise ValueError("V1 requires visual blocks 5/11/17 and 2x2 merger")
        try:
            vision_source = inspect.getsource(type(visual).forward)
        except (OSError, TypeError):
            vision_source = ""
        if "window_index" in vision_source or "reverse_indices" in vision_source:
            raise RuntimeError("V1 requires the V0-audited block-major visual ordering")
        self.config = base_model.config
        self.generation_config = getattr(base_model, "generation_config", None)

        # Same construction and RNG-consumption order as V0 through value_blocks.
        generator = torch.Generator(device="cpu").manual_seed(self.init_seed)
        rows = torch.randint(embedding.shape[0], (20,), generator=generator)
        self.p20 = nn.Parameter(embedding.detach()[rows.to(embedding.device)].float().clone())
        self.visual_s8 = nn.Parameter(torch.empty(8, 1024, device=embedding.device))
        self.visual_av10 = nn.Parameter(torch.empty(10, 1024, device=embedding.device))
        nn.init.normal_(self.visual_s8, std=0.02)
        nn.init.normal_(self.visual_av10, std=0.02)
        self.text_projection = nn.Linear(2560, QUESTION_WIDTH, bias=False)
        self.question_depthwise = nn.Conv1d(
            QUESTION_WIDTH, QUESTION_WIDTH, 3, padding=1, groups=QUESTION_WIDTH,
        )
        self.question_pointwise = nn.Conv1d(QUESTION_WIDTH, QUESTION_WIDTH, 1)
        self.question_norm = nn.LayerNorm(QUESTION_WIDTH)
        self.question_pool = nn.Linear(QUESTION_WIDTH, 1, bias=False)
        self.query_heads = nn.ModuleList(nn.Linear(QUESTION_WIDTH, QUESTION_WIDTH) for _ in LAYERS)
        self.key_norms = nn.ModuleList(nn.LayerNorm(1024) for _ in LAYERS)
        self.key_heads = nn.ModuleList(nn.Linear(1024, QUESTION_WIDTH, bias=False) for _ in LAYERS)
        self.layer_gate = nn.Linear(QUESTION_WIDTH, 3)
        self.value_norms = nn.ModuleList(nn.LayerNorm(2560) for _ in LAYERS)
        self.value_blocks = nn.ModuleList(nn.Linear(2560, BLOCK_WIDTH, bias=False) for _ in LAYERS)
        self.prefix_output = nn.Linear(192, 2560)
        nn.init.normal_(self.prefix_output.weight, mean=0.0, std=OUTPUT_INIT_STD)
        nn.init.zeros_(self.prefix_output.bias)
        if cosine_qk:
            self.method_name = COSINE_QK_METHOD
            self.map_logit_scales = nn.Parameter(self.p20.new_full(
                (len(LAYERS),), math.log(INITIAL_LOGIT_SCALE),
            ))
        for module in (
            self.text_projection, self.question_depthwise, self.question_pointwise,
            self.question_norm, self.question_pool, self.query_heads,
            self.key_norms, self.key_heads, self.layer_gate, self.value_norms,
            self.value_blocks, self.prefix_output,
        ):
            module.to(device=embedding.device, dtype=torch.float32)
        print(
            "[V1_INIT_AUDIT] common_order=V0_through_value_blocks "
            "visual18_order=S8_then_Av10 visual18_std=0.02 "
            f"s8_actual_std={float(self.visual_s8.detach().std()):.8f} "
            f"av10_actual_std={float(self.visual_av10.detach().std()):.8f} "
            f"output_std={float(self.prefix_output.weight.detach().std()):.8f} "
            "output_bias_zero=True"
        )
        visual.blocks[17] = _Visual18Block(visual.blocks[17], self)
        self._active = False
        self._features: dict[int | str, torch.Tensor] = {}
        self._expected_visual_segments = 0
        self._expected_visual_patches = 0
        self.debug_context: dict[str, torch.Tensor] = {}
        self.first_batch_diagnostics: dict[str, float] | None = None
        self.first_backward_gradients: dict[str, float] = {}
        self._first_grad_handles = []
        self.last_injection_audit: dict[str, Any] | None = None
        # Read-only diagnostics; unset in training and ordinary V1 inference.
        self.diagnostic_question_ids: torch.Tensor | None = None
        self.diagnostic_uniform_maps = False
        self.diagnostic_condition_features: dict[int | str, torch.Tensor] | None = None
        self.diagnostic_capture_features = False
        self.diagnostic_probe: dict[str, Any] | None = None
        self.diagnostic_prefill_calls = 0
        self._install_capture_hooks()
        self._install_first_backward_hooks()
        self._audit_parameters()

    def install_wg(self, variant):
        if hasattr(self, "w3_read_layout") and variant != "w3":
            raise ValueError("Layer controls require W3")
        if self.method_name != "visual_selection_prefix_p20_v1" or variant not in WG_TOTALS:
            raise ValueError("WG variants require original split18 V1")
        self.wg_variant = variant
        self.method_name += "_" + variant
        if hasattr(self, "w3_read_layout"):
            self.method_name += "_read_" + self.w3_read_layout
        if variant == "g2":
            self.gate_pool = deepcopy(self.question_pool)
            for handle in self._first_grad_handles:
                handle.remove()
            self._first_grad_handles.clear()
            self._install_first_backward_hooks()
        self._audit_parameters()

    @torch.no_grad()
    def install_w3_width(self, width: int):
        """Resize each read/write pair after the shared V1 initialization audit."""
        if self.method_name != "visual_selection_prefix_p20_v1_w3" or width not in W3_WIDTH_TOTALS:
            raise ValueError("H5 requires plain W3 and width 32, 128 or 512")
        # Match channels within each block. Draw extra channels separately
        # without advancing the training RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.init_seed + 5000)
            blocks = nn.ModuleList(nn.Linear(2560, width, bias=False) for _ in LAYERS)
            output = nn.Linear(len(LAYERS) * width, 2560)
            nn.init.normal_(output.weight, mean=0.0, std=OUTPUT_INIT_STD)
        blocks.to(self.prefix_output.weight)
        output.to(self.prefix_output.weight)
        shared = min(width, BLOCK_WIDTH)
        for i, (old, new) in enumerate(zip(self.value_blocks, blocks)):
            new.weight[:shared].copy_(old.weight[:shared])
            start, previous = i * width, i * BLOCK_WIDTH
            output.weight[:, start:start+shared].copy_(
                self.prefix_output.weight[:, previous:previous+shared])
        output.bias.copy_(self.prefix_output.bias)
        for handle in self._first_grad_handles:
            handle.remove()
        self._first_grad_handles.clear()
        self.value_blocks, self.prefix_output = blocks, output
        self.w3_block_width = width
        self.method_name += f"_width_{width}"
        self._install_first_backward_hooks()
        self._audit_parameters()

    @torch.no_grad()
    def install_w3_screen(self, screen):
        """Apply one H4, H2 or H3 change after the common W3 initialization."""
        if self.method_name != "visual_selection_prefix_p20_v1_w3" or screen not in W3_SCREENS:
            raise ValueError("Expected one H4/H2/H3 control on plain W3")
        d, sizes, _ = W3_SCREENS[screen]
        if screen in H3_VISUAL_SIZES:
            # Retain the original optimizer group names and their respective
            # initial rows. Use a separate RNG for the extra V36 rows.
            gen = torch.Generator(device="cpu").manual_seed(self.init_seed + 3000)
            for name, count in zip(("visual_s8", "visual_av10"), H3_VISUAL_SIZES[screen]):
                old = getattr(self, name)
                if count <= len(old):
                    resized = old[:count].clone()
                else:
                    extra = torch.randn(count - len(old), old.size(1), generator=gen,
                                        device="cpu", dtype=torch.float32) * 0.02
                    resized = torch.cat((old, extra.to(old)))
                setattr(self, name, nn.Parameter(resized))
        elif d != QUESTION_WIDTH:
            # Keep shared random draws, correcting the default fan-in scale
            # wherever the input width changes. K, Value and writer stay intact.
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(self.init_seed + 4000)
                modules = {
                    "text_projection": nn.Linear(2560, d, bias=False),
                    "question_depthwise": nn.Conv1d(d, d, 3, padding=1, groups=d),
                    "question_pointwise": nn.Conv1d(d, d, 1),
                    "question_norm": nn.LayerNorm(d),
                    "question_pool": nn.Linear(d, 1, bias=False),
                    "query_heads": nn.ModuleList(nn.Linear(d, QUESTION_WIDTH) for _ in LAYERS),
                    "layer_gate": nn.Linear(d, 3),
                }
            for name, module in modules.items():
                module.to(self.p20)
                scale = 1.0 if name in ("text_projection", "question_depthwise", "question_norm") else math.sqrt(QUESTION_WIDTH / d)
                old = dict(getattr(self, name).named_parameters())
                for key, param in module.named_parameters():
                    shared = tuple(slice(0, min(a, b)) for a, b in zip(param.shape, old[key].shape))
                    param[shared].copy_(old[key][shared] * scale)
                setattr(self, name, module)
        else:
            # Extend each group in 3/4/3 increments so the same initialized
            # rows stay in the same branch at every length, including P30.
            original = self.p20.split(WG_CONFIG["w3"]["groups"])
            parts = [old[:n] for old, n in zip(original, sizes)]
            if sum(sizes) > len(self.p20):
                embed = self.get_input_embeddings().weight.detach()
                gen = torch.Generator(device="cpu").manual_seed(self.init_seed)
                rows = torch.randint(embed.shape[0], (sum(sizes),), generator=gen)
                extra = embed[rows[len(self.p20):].to(embed.device)].to(self.p20)
                for block in extra.split(10):
                    parts = [torch.cat((old, new)) for old, new in
                             zip(parts, block.split((3, 4, 3)))]
            if tuple(map(len, parts)) != sizes:
                raise RuntimeError("H2 prefix group length mismatch")
            self.p20 = nn.Parameter(torch.cat(parts))
        self.w3_screen = screen
        self.question_width = d
        self.prefix_tokens = sum(sizes)
        self.method_name = f"visual_selection_prefix_p{self.prefix_tokens}_v1_w3_{screen}"
        for handle in self._first_grad_handles:
            handle.remove()
        self._first_grad_handles.clear()
        self._install_first_backward_hooks()
        self._audit_parameters()

    def _wg_config(self):
        config = WG_CONFIG[self.wg_variant]
        if self.w3_screen:
            return dict(config, groups=list(W3_SCREENS[self.w3_screen][1]))
        return config

    def install_token_reading(self, mode):
        if self.method_name != "visual_selection_prefix_p20_v1_w3" or mode not in ("a1", "a2"):
            raise ValueError("Token reading requires unmodified W3")
        self.token_reading = mode
        self.method_name += "_" + mode
        if mode == "a2":
            self.visual_pool_gamma = nn.Parameter(self.p20.new_ones(len(LAYERS), dtype=torch.float32))
            for handle in self._first_grad_handles:
                handle.remove()
            self._first_grad_handles.clear()
            self._install_first_backward_hooks()
        self._audit_parameters()

    def install_triple17(self):
        if self.method_name != "visual_selection_prefix_p20_v1_w3":
            raise ValueError("Three independent L17 readers require plain W3")
        # Existing capture hooks check selection_layers at runtime. Keep every
        # Q/K, normalization, gate and projection tensor in its original slot.
        self.selection_layers = (17, 17, 17)
        self.triple17 = True
        self.method_name += "_triple17"
        self._audit_parameters()

    def install_single17(self):
        if self.method_name not in ("visual_selection_prefix_p20_v1_w3", "visual_selection_prefix_p20_v1_w3_a1"):
            raise ValueError("Single-layer readout requires W3 or W3 A1")
        self.method_name += "_single17"
        self._retain_single17_reader()

    def _retain_single17_reader(self):
        # Start from the identical full initialization, retaining only the L17 reader.
        self.selection_layers = (17,)
        self.single17 = True
        for name in ("query_heads", "key_heads", "key_norms"):
            setattr(self, name, nn.ModuleList([getattr(self, name)[2]]))
        for handle in self._first_grad_handles:
            handle.remove()
        self._first_grad_handles.clear()
        self._install_first_backward_hooks()
        self._audit_parameters()

    def install_spatial_reading(self, mode):
        if self.method_name != "visual_selection_prefix_p20_v1_w3" or mode not in SPATIAL_EXTRA:
            raise ValueError("Spatial reading requires unmodified W3")
        self.spatial_reading = mode
        self.method_name += "_" + mode
        if mode == "e":
            self.reference_queries = nn.Parameter(torch.stack(
                [head.bias.detach() for head in self.query_heads]))
            self.delta_scale = 0.25
        else:
            with torch.random.fork_rng(devices=[]):
                self.match_heads = nn.ModuleList(nn.ModuleDict({
                    "key": nn.Linear(128, 32),
                    "question": nn.Linear(128, 32, bias=False),
                    "score": nn.Linear(32, 1, bias=False),
                }) for _ in LAYERS).to(self.p20.device)
        for handle in self._first_grad_handles:
            handle.remove()
        self._first_grad_handles.clear()
        self._install_first_backward_hooks()
        self._audit_parameters()

    def install_value_variant(self, variant):
        if self.method_name != "visual_selection_prefix_p20_v1" or variant not in VALUE_TOTALS:
            raise ValueError("Value variants require original split18 V1")
        if variant == "e0b":
            install_head(self, "d2")
        if variant == "e4b":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.init_seed)
                self.value_norms = nn.ModuleList(nn.LayerNorm(1024) for _ in LAYERS).to(self.p20.device)
                self.value_blocks = nn.ModuleList(
                    nn.Linear(1024, BLOCK_WIDTH, bias=False) for _ in LAYERS
                ).to(self.p20.device)
            for handle in self._first_grad_handles:
                handle.remove()
            self._first_grad_handles.clear()
            self._install_first_backward_hooks()
        self.value_variant = variant
        self.method_name = "visual_selection_prefix_p20_v1_" + variant
        self._audit_parameters()

    def cosine_scales(self) -> torch.Tensor:
        return self.map_logit_scales.float().clamp(max=math.log(MAX_LOGIT_SCALE)).exp()

    def cosine_config(self) -> dict[str, Any]:
        return {
            "initial_scale": INITIAL_LOGIT_SCALE, "max_scale": MAX_LOGIT_SCALE,
            "scales_by_layer": dict(zip(self.selection_layers, self.cosine_scales().detach().tolist())),
        }

    def trainable_parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        groups = {
            "p20": [self.p20], "visual_s8": [self.visual_s8],
            "visual_av10": [self.visual_av10],
            "question_context": list(self.text_projection.parameters())
            + list(self.question_depthwise.parameters()) + list(self.question_pointwise.parameters())
            + list(self.question_norm.parameters()) + list(self.question_pool.parameters()),
            "maps": list(self.query_heads.parameters()) + list(self.key_norms.parameters())
            + list(self.key_heads.parameters()),
            "layer_condition": list(self.layer_gate.parameters()) + list(self.value_norms.parameters())
            + list(self.value_blocks.parameters()),
            "prefix_output": list(self.prefix_output.parameters()),
        }
        if self.method_name == COSINE_QK_METHOD:
            groups["map_logit_scales"] = [self.map_logit_scales]
        if hasattr(self, "interaction"):
            groups["interaction"] = list(self.interaction.parameters())
        if hasattr(self, "gate_pool"):
            groups["question_context"].extend(self.gate_pool.parameters())
        if hasattr(self, "visual_pool_gamma"):
            groups["maps"].append(self.visual_pool_gamma)
        if hasattr(self, "reference_queries"):
            groups["maps"].append(self.reference_queries)
        if hasattr(self, "match_heads"):
            groups["maps"].extend(self.match_heads.parameters())
        return groups

    def _audit_parameters(self) -> dict[str, int]:
        groups = self.trainable_parameter_groups()
        grouped = [p for values in groups.values() for p in values]
        active = [p for p in self.parameters() if p.requires_grad]
        if len(grouped) != len({id(p) for p in grouped}) or {id(p) for p in grouped} != {id(p) for p in active}:
            raise RuntimeError("V1 parameter groups are not a unique complete partition")
        counts = {name: sum(p.numel() for p in values) for name, values in groups.items()}
        expected = EXPECTED_GROUP_COUNTS.copy()
        if self.method_name == COSINE_QK_METHOD:
            expected["map_logit_scales"] = len(LAYERS)
        head = getattr(self, "write_head", None)
        if head == "d2":
            expected["interaction"] = 12_512
        elif head == "d3":
            expected.update(layer_condition=555_907, prefix_output=412_160)
        total = TOTALS.get(head, EXPECTED_TRAINABLE + expected.get("map_logit_scales", 0))
        if self.w3_screen:
            d, sizes, total = W3_SCREENS[self.w3_screen]
            expected["p20"] = sum(sizes) * 2560
            expected["question_context"] = d * (2568 + d)
            expected["maps"] += 3 * QUESTION_WIDTH * (d - QUESTION_WIDTH)
            expected["layer_condition"] += 3 * (d - QUESTION_WIDTH)
            if self.w3_screen in H3_VISUAL_SIZES:
                low, high = H3_VISUAL_SIZES[self.w3_screen]
                expected.update(visual_s8=low * 1024, visual_av10=high * 1024)
        if self.w3_block_width != BLOCK_WIDTH:
            delta = len(LAYERS) * (self.w3_block_width - BLOCK_WIDTH) * 2560
            expected["layer_condition"] += delta
            expected["prefix_output"] += delta
            total = W3_WIDTH_TOTALS[self.w3_block_width]
        if getattr(self, "single17", False):
            expected["maps"] -= SINGLE17_REMOVED
            total -= SINGLE17_REMOVED
        if hasattr(self, "spatial_reading"):
            expected["maps"] += SPATIAL_EXTRA[self.spatial_reading]
            total += SPATIAL_EXTRA[self.spatial_reading]
        if hasattr(self, "visual_pool_gamma"):
            expected["maps"] += len(LAYERS)
            total += len(LAYERS)
        if getattr(self, "wg_variant", None) == "g2":
            expected["question_context"] += 128
            total = WG_TOTALS["g2"]
        if getattr(self, "value_variant", None) == "e4b":
            expected["layer_condition"] = 203_139
            total = VALUE_TOTALS["e4b"]
        if counts != expected or sum(counts.values()) != total:
            raise RuntimeError(f"V1 parameter budget mismatch: {counts}")
        if any(p.requires_grad for p in self.base_model.parameters()):
            raise RuntimeError("V1 backbone is not frozen")
        if hasattr(self, "offset_down") or hasattr(self, "offset_up"):
            raise RuntimeError("V0 question-offset modules leaked into V1")
        print(f"[V1_PARAMETER_AUDIT] {json.dumps(counts, sort_keys=True)} total={sum(counts.values())}")
        return counts

    def get_input_embeddings(self):
        return self.base_model.get_input_embeddings()

    def _prefix_shift(self, condition: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "write_head"):
            return write_shift(self, condition)
        x = torch.relu(condition)
        base = self.prefix_output(x)
        if getattr(self, "wg_variant", None) not in ("w3", "w3f"):
            return base
        config = self._wg_config()
        sizes = config["groups"]
        parts = [torch.nn.functional.linear(a,w) for a,w in
                 zip(x.split(self.w3_block_width,1),self.prefix_output.weight.split(self.w3_block_width,1))]
        center = sum(n*b for n,b in zip(sizes,parts))/sum(sizes)
        scale = config["scale"]
        if not self.training and self.wg_variant == "w3":
            scale = getattr(self, "w3_eval_scale", scale)
        if config.get("detach_residual"):
            # Keep the shared base differentiable, including its projection weights.
            parts = [part.detach() for part in parts]
            center = center.detach()
        shift = torch.cat([(base + scale*(b-center))[:,None].expand(-1,n,-1)
                           for n,b in zip(sizes,parts)],dim=1)
        with torch.no_grad():
            y = shift.float()
            gram = y @ y.transpose(1,2)
            energy = y.square().sum((1,2)).clamp_min(1e-18)
            self._prefix_shift_debug = {
                "w3_rank": (energy.square()/gram.square().sum((1,2)).clamp_min(1e-36)).mean(),
                "w3_residual_energy": ((y-y.mean(1,keepdim=True)).square().sum((1,2))/energy).mean(),
            }
        return shift

    def _expand(self, batch: dict[str, Any]):
        batch = dict(batch)
        ids = batch.pop("input_ids")
        attention = batch.pop("attention_mask")
        source_ids = batch.pop("question_source_ids")
        source_mask = batch.pop("question_source_mask")
        if ids.ndim != 2 or ids.shape != attention.shape:
            raise ValueError("V1 input and attention shape mismatch")
        if source_ids.ndim != 2 or source_ids.shape != source_mask.shape or source_ids.shape[0] != ids.shape[0]:
            raise ValueError("V1 independent question IDs/mask mismatch")
        if not bool(source_mask.any(dim=1).all()):
            raise ValueError("V1 requires nonempty standalone raw question tokens")
        labels = batch.pop("labels", None)
        bsz = ids.shape[0]
        pad_id = int(getattr(self.config, "pad_token_id", 0) or 0)
        prefix_shape = (bsz, self.prefix_tokens)
        batch["input_ids"] = torch.cat((ids.new_full(prefix_shape, pad_id), ids), dim=1)
        batch["attention_mask"] = torch.cat((attention.new_ones(prefix_shape), attention), dim=1)
        if labels is not None:
            batch["labels"] = torch.cat((labels.new_full(prefix_shape, -100), labels), dim=1)
        return batch, source_ids, source_mask

    @contextmanager
    def _injection(self, ids: torch.Tensor, grid: torch.Tensor,
                   source_ids: torch.Tensor, source_mask: torch.Tensor) -> Iterator[None]:
        if self._active:
            raise RuntimeError("V1 injection is not reentrant")
        self._active = True
        self._features = {}
        self._expected_visual_segments = int(grid[:, 0].sum())
        self._expected_visual_patches = int(grid.prod(dim=1).sum())
        question, valid = self._question_embeddings(source_ids, source_mask)
        if self.diagnostic_question_ids is not None:
            donor = self.diagnostic_question_ids.to(source_ids.device)
            donor_mask = torch.ones_like(donor, dtype=torch.bool)
            question, valid = self._question_embeddings(donor, donor_mask)
        embeddings = self.get_input_embeddings()
        language = self.base_model.model.language_model
        prefill_done = False
        n = self.prefix_tokens

        def replace_p20(_module, _inputs, output):
            if output.ndim != 3 or output.shape[1] != ids.shape[1] or prefill_done:
                return output
            prompt = self.p20.to(output.dtype).unsqueeze(0).expand(output.shape[0], -1, -1)
            return torch.cat((prompt, output[:, n:]), dim=1)

        def condition_p20(_module, args, kwargs):
            nonlocal prefill_done
            if prefill_done:
                return args, kwargs
            inputs = kwargs.get("inputs_embeds")
            if inputs is None or inputs.shape[:2] != ids.shape or inputs.shape[1] < n:
                raise RuntimeError("V1 prefill inputs_embeds shape mismatch")
            if self.diagnostic_probe is not None:
                self.diagnostic_probe["grid"] = grid.detach().cpu().clone()
                if self.diagnostic_capture_features:
                    self.diagnostic_probe["features"] = {
                        key: value.detach().float().cpu().clone()
                        for key, value in self._features.items()
                    }
            condition, map_debug = self._condition(
                question, valid, grid, probe=self.diagnostic_probe,
            )
            shift = self._prefix_shift(condition)
            if shift.ndim == 2 and shift.shape == (inputs.shape[0], inputs.shape[-1]):
                applied_shift = shift[:, None, :]
            elif shift.ndim == 3 and shift.shape == inputs[:, :n].shape:
                applied_shift = shift
            else:
                raise RuntimeError("conditional P20 shift has invalid shape")
            if self.diagnostic_probe is not None:
                self.diagnostic_probe["shift"] = shift.detach().float().cpu().clone()
                self.diagnostic_probe["condition"] = condition.detach().float().cpu().clone()
                self.diagnostic_probe["p20_rms"] = float(self.p20.detach().float().square().mean().sqrt())
            prompt = inputs[:, :n] + applied_shift.to(inputs.dtype)
            kwargs = dict(kwargs)
            kwargs["inputs_embeds"] = torch.cat((prompt, inputs[:, n:]), dim=1)
            if not torch.equal(kwargs["inputs_embeds"][:, n:], inputs[:, n:]):
                raise RuntimeError("V1 modified native chat embeddings")
            if not bool(torch.isfinite(shift).all()):
                raise RuntimeError("conditional P20 shift is nonfinite")
            actual_delta = prompt.float() - inputs[:, :n].float()
            shared_delta_error = (actual_delta - actual_delta[:, :1]).abs().max()
            # Includes intentional W3 group differences and bf16 rounding.
            p_rms = self.p20.square().mean().sqrt().clamp_min(1e-8)
            s_rms = applied_shift.square().mean().sqrt()
            self.debug_context = {
                **map_debug,
                **getattr(self, "_prefix_shift_debug", {}),
                "question_rms": question[valid].square().mean().sqrt().detach(),
                "condition_rms": condition.square().mean().sqrt().detach(),
                "native_value_rms": self._features["value"].float().square().mean().sqrt().detach(),
                "offset_rms": s_rms.detach(), "p20_rms": p_rms.detach(),
                "offset_to_p20_rms": (s_rms / p_rms).detach(),
                "question_tokens": valid.sum().float().detach(),
            }
            if self.training and self.first_batch_diagnostics is None:
                self.first_batch_diagnostics = {k: float(v.float()) for k, v in self.debug_context.items()}
            self.last_injection_audit = {
                "prefix_only": True, "positions": n,
                "max_effective_delta_spread_bf16": float(shared_delta_error),
                "native_embeddings_unchanged": True,
            }
            prefill_done = True
            self.diagnostic_prefill_calls += 1
            return args, kwargs

        embedding_hook = embeddings.register_forward_hook(replace_p20)
        language_hook = language.register_forward_pre_hook(condition_p20, with_kwargs=True)
        try:
            yield
            if not prefill_done:
                raise RuntimeError("V1 prefill did not reach the LLM")
        finally:
            language_hook.remove()
            embedding_hook.remove()
            self._features = {}
            self._active = False

    def forward(self, **kwargs: Any):
        expanded, source_ids, source_mask = self._expand(kwargs)
        with self._injection(expanded["input_ids"], expanded["image_grid_thw"], source_ids, source_mask):
            return self.base_model(**expanded)

    def generate(self, **kwargs: Any):
        expanded, source_ids, source_mask = self._expand(kwargs)
        with self._injection(expanded["input_ids"], expanded["image_grid_thw"], source_ids, source_mask):
            return self.base_model.generate(**expanded)

    def save_v1(self, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        config = {
            "method": self.method_name, "init_seed": self.init_seed,
            "layers": list(self.selection_layers), "question_width": self.question_width,
            "block_width": BLOCK_WIDTH, "condition_width": 192,
            "visual_tokens": [8, 10], "prefix_tokens": self.prefix_tokens,
            "output_init_distribution": "normal", "output_init_std": OUTPUT_INIT_STD,
            "trainable_parameters": self._audit_parameters(),
        }
        if self.method_name == COSINE_QK_METHOD:
            config["cosine_qk"] = self.cosine_config()
        if hasattr(self, "value_variant"):
            config.update(value_variant=self.value_variant, value_pre_ln_eps=1e-6,
                          value_width=1024 if self.value_variant == "e4b" else 2560)
        if hasattr(self, "wg_variant"):
            config.update(wg_variant=self.wg_variant, wg_config=self._wg_config())
        if self.w3_screen:
            config.update(w3_screen=self.w3_screen, spatial_qk_width=QUESTION_WIDTH)
        if self.w3_screen in H3_VISUAL_SIZES:
            config.update(visual_tokens=list(H3_VISUAL_SIZES[self.w3_screen]),
                          visual_prompt_layers=[17])
        if self.w3_block_width != BLOCK_WIDTH:
            config.update(w3_block_width=self.w3_block_width, block_width=self.w3_block_width,
                          condition_width=self.prefix_output.in_features, visual_prompt_layers=[17],
                          output_branches=3)
        if hasattr(self, "spatial_reading"):
            config.update(spatial_reading=self.spatial_reading)
            if self.spatial_reading == "e":
                config.update(delta_scale=self.delta_scale)
            else:
                config.update(match_width=32)
        if getattr(self, "single17", False):
            config.update(single17=True, output_branches=3)
        if getattr(self, "triple17", False):
            config.update(triple17=True, output_branches=3, visual_prompt_layers=[17])
        if hasattr(self, "w3_read_layout"):
            config.update(w3_read_layout=self.w3_read_layout, output_branches=3, visual_prompt_layers=[17])
        if hasattr(self, "token_reading"):
            config.update(token_reading=self.token_reading)
            if self.token_reading == "a2":
                config.update(visual_pool_gamma=self.visual_pool_gamma.detach().cpu().tolist(),
                              visual_pool_temperature=1.0)
        if hasattr(self, "write_head"):
            config.update(write_head=self.write_head, condition_width=self.prefix_output.in_features,
                          block_width={"d1": 32, "d2": 64, "d3": 160}[self.write_head])
        with (path / CONFIG_NAME).open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
        torch.save(
            {name: p.detach().cpu() for name, p in self.named_parameters() if p.requires_grad},
            path / WEIGHTS_NAME,
        )

    def load_v1(self, checkpoint_dir: str | Path) -> None:
        path = Path(checkpoint_dir)
        with (path / CONFIG_NAME).open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        if config.get("method") != self.method_name or tuple(config.get("layers", ())) != self.selection_layers:
            raise ValueError("V1 checkpoint architecture mismatch")
        if int(config["init_seed"]) != self.init_seed:
            raise ValueError("V1 checkpoint seed mismatch")
        if self.w3_screen in H3_VISUAL_SIZES and (
            config.get("visual_tokens") != list(H3_VISUAL_SIZES[self.w3_screen])
            or config.get("visual_prompt_layers") != [17]
        ):
            raise ValueError("Inconsistent H3 visual prompt layout")
        if self.w3_screen and (
            config.get("w3_screen") != self.w3_screen or config.get("wg_config") != self._wg_config()
            or config.get("prefix_tokens") != self.prefix_tokens
            or config.get("question_width") != self.question_width
            or config.get("spatial_qk_width") != QUESTION_WIDTH
        ):
            raise ValueError("Inconsistent W3 screen checkpoint")
        state = torch.load(path / WEIGHTS_NAME, map_location="cpu", weights_only=True)
        parameters = {name: p for name, p in self.named_parameters() if p.requires_grad}
        if set(state) != set(parameters):
            raise ValueError("V1 checkpoint trainable tensor set mismatch")
        for name, parameter in parameters.items():
            if tuple(state[name].shape) != tuple(parameter.shape):
                raise ValueError(f"V1 checkpoint tensor shape mismatch: {name}")
            parameter.data.copy_(state[name].to(parameter.device))
