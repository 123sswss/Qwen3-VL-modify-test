#!/usr/bin/env python3
"""Single V1 train with a real-batch preflight for PathVQA, SLAKE, or RSVQA-LR."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText, AutoProcessor, Trainer, TrainerCallback,
    TrainingArguments,
)

from pathvqa.cross_domain import COUNTS, CrossStore
from pathvqa.data_pipeline import PathVQADataCollator, PathVQADataset, PathVQAParquetStore
from pathvqa.answer_supervision import ANSWER_WEIGHT, STOP_WEIGHT, answer_forward, answer_labels
from pathvqa.pathvqa_official_eval import build_prompt
from pathvqa.w3_short_schedule import group_lambdas, group_schedule
from RSVQA.data_pipeline import RSVQADataCollator, RSVQALRDataset
from slake.data_pipeline import SLAKEDataCollator, SLAKEDataset
from slake.visual_selection_offset import VisualSelectionOffsetModel
from slake.visual_selection_prefix import (EXPECTED_TRAINABLE, VisualSelectionPrefixModel,
                                           VALUE_TOTALS, WG_TOTALS, SPATIAL_EXTRA, SINGLE17_REMOVED,
                                           W3_READ_LAYOUTS, W3_WIDTH_TOTALS, W3_SCREENS)
from slake.visual_selection_write_heads import TOTALS, install_head
from slake.visual_selection_prefix_v20 import VisualSelectionPrefixV20Model
from slake.visual_selection_prefix_ablation import ABLATION_CLASSES, EXPECTED_TOTALS, W3_ABLATIONS, READ_EXTRA
from slake.visual_selection_prefix_direct import (
    EXPECTED_TRAINABLE_DIRECT,
    VisualSelectionPrefixDirectModel,
)
from slake.visual_selection_prefix_evidence import (
    TOTAL_PREFIX_TOKENS,
    VisualSelectionPrefixEvidenceModel,
)
from slake.visual_selection_prefix_interface import VisualSelectionPrefixInterface
from slake.visual_selection_prefix_visual20 import (
    EXPECTED_TRAINABLE_VISUAL20,
    VisualSelectionPrefixVisual20Model,
)
from slake.visual_selection_prefix_deep5 import (
    DEEP_VISUAL_LAYERS,
    DEEP_VISUAL_TOKENS_PER_LAYER,
    EXPECTED_TRAINABLE_DEEP5,
    VisualSelectionPrefixDeep5Model,
)
from slake.visual_selection_prefix_deep20_split_lr import (
    DEEP_VISUAL_TOKENS_PER_GROUP,
    EXPECTED_TRAINABLE_DEEP20_SPLIT_LR,
    VisualSelectionPrefixDeep20SplitLRModel,
)


class RawQuestionDataset(Dataset):
    def __init__(self, source: Dataset, tokenizer, *, answer_90_10=False, s4=None) -> None:
        self.source = source
        self.tokenizer = tokenizer
        self.s4 = s4
        self.answer_90_10 = answer_90_10
        if answer_90_10:
            self.newline_id, = tokenizer.encode("\n", add_special_tokens=False)
            self.end_id = source.im_end_token_id

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        row = dict(self.source[index])
        if self.s4 == "b":
            from pathvqa.pathvqa_vqa_metric import answer_type
            row["s4_open"] = answer_type(self.source.data[index]["answer"]) == "free-form"
        if self.answer_90_10:
            row["labels"] = answer_labels(row["labels"], self.newline_id, self.end_id)
        question = str(self.source.data[index]["question"]).strip()
        ids = self.tokenizer.encode(question, add_special_tokens=False)
        if not ids:
            raise ValueError(f"empty independent raw question at row {index}")
        row["question_source_ids"] = torch.tensor(ids, dtype=row["input_ids"].dtype)
        return row


class RawQuestionCollator:
    def __init__(self, processor, base_collator=None) -> None:
        self.base = base_collator or PathVQADataCollator(processor)

    def __call__(self, features):
        features = [dict(row) for row in features]
        source = [row.pop("question_source_ids") for row in features]
        flags = [r.pop("s4_open") for r in features] if "s4_open" in features[0] else None
        batch = self.base(features)
        batch["question_source_ids"] = pad_sequence(source, batch_first=True, padding_value=0)
        batch["question_source_mask"] = pad_sequence(
            [torch.ones_like(ids, dtype=torch.bool) for ids in source],
            batch_first=True, padding_value=False,
        )
        keys = (
            "input_ids", "attention_mask", "pixel_values", "image_grid_thw",
            "labels", "question_source_ids", "question_source_mask",
        )
        if "prompt_mask" in batch:
            keys += ("prompt_mask",)
        if flags is not None:
            batch["s4_open"] = torch.tensor(flags, dtype=torch.bool)
            keys += ("s4_open",)
        return {key: batch[key] for key in keys}


class V1Trainer(Trainer):
    def __init__(self, *args, visual_av10_learning_rate: float = 1e-4,
                 read_write_learning_rate: float = 1e-4, head_learning_rates=None, **kwargs):
        self.read_write_learning_rate = float(read_write_learning_rate)
        self.head_learning_rates = head_learning_rates
        self.visual_av10_learning_rate = float(visual_av10_learning_rate)
        if self.visual_av10_learning_rate not in (3e-5, 1e-4):
            raise ValueError("V1 Visual18 Av10 learning rate must be 3e-5 or 1e-4")
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        groups = self.model.trainable_parameter_groups()
        rates = {
            "p20": 0.3,
            "question_context": 1e-4, "maps": 1e-4,
            "layer_condition": 1e-4,
        }
        if "map_logit_scales" in groups:
            rates["map_logit_scales"] = 1e-3
        if "question_reads" in groups:
            rates["question_reads"] = self.read_write_learning_rate
        if "interaction" in groups:
            rates["interaction"] = self.read_write_learning_rate
        if "alpha" in groups:
            rates["alpha"] = 1e-4
        else:
            rates["prefix_output"] = 1e-4
        if "visual_deep_low_prompts" in groups:
            rates["visual_deep_low_prompts"] = 3e-5
            rates["visual_deep_high_prompts"] = 1e-4
        elif "visual_deep_prompts" in groups:
            rates["visual_deep_prompts"] = 1e-4
        elif "visual_prompt20" in groups:
            rates["visual_prompt20"] = 1e-4
        else:
            rates["visual_s8"] = 3e-5
            rates["visual_av10"] = self.visual_av10_learning_rate
        if getattr(self.model, "ablation_mode", None):
            rates = {name: rates[name] for name in groups}
        if (self.head_learning_rates is not None or self.read_write_learning_rate != 1e-4
                or getattr(self.model, "wg_variant", None) == "w3"):
            # Split optimizer groups only: keep model construction and RNG unchanged.
            groups = dict(groups)
            projections = list(self.model.value_blocks.parameters())
            projection_ids = {id(p) for p in projections}
            groups["layer_condition"] = [
                p for p in groups["layer_condition"] if id(p) not in projection_ids
            ]
            groups["value_projection"] = projections
            rates["value_projection"], rates["prefix_output"] = (
                self.head_learning_rates or (self.read_write_learning_rate,) * 2
            )
        if set(rates) != set(groups):
            raise RuntimeError(f"V1 optimizer/group mismatch: rates={set(rates)} groups={set(groups)}")
        grouped = [p for parameters in groups.values() for p in parameters]
        active = [p for p in self.model.parameters() if p.requires_grad]
        if len(grouped) != len({id(p) for p in grouped}) or {id(p) for p in grouped} != {id(p) for p in active}:
            raise RuntimeError("V1 optimizer parameters are not a unique complete partition")
        self.configured_group_learning_rates = dict(rates)
        self.model._audit_parameters()
        self.optimizer = torch.optim.AdamW([
            {"params": groups[name], "lr": lr, "weight_decay": 0.0, "group_name": name}
            for name, lr in rates.items()
        ], betas=(0.9, 0.999), eps=1e-8)
        policy = ("static_warmup_ratio=0.03 dynamic_warmup_steps=93 scheduler=w3_grouped"
                  if self.short_schedule == "B" else "warmup_ratio=0.03 scheduler=linear")
        print(f"[V1_OPTIMIZER] rates={json.dumps(rates)} {policy}")
        return self.optimizer

    short_schedule = None

    def create_scheduler(self, num_training_steps, optimizer=None):
        if not self.short_schedule:
            return super().create_scheduler(num_training_steps, optimizer=optimizer)
        if self.lr_scheduler is None:
            opt = self.optimizer if optimizer is None else optimizer
            names = [g["group_name"] for g in opt.param_groups]
            self.short_plan = group_schedule(names, num_training_steps, self.short_schedule)
            if self.args.get_warmup_steps(num_training_steps) != self.short_plan["p20"]["warmup"]:
                raise ValueError("Unexpected warmup for the W3 budget study")
            print("[W3_SCHEDULE] " + json.dumps(self.short_plan), flush=True)
            if self.short_schedule == "A":
                return super().create_scheduler(num_training_steps, optimizer=opt)
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                opt, group_lambdas(self.short_plan))
            self._created_lr_scheduler = True
        return self.lr_scheduler


class AnswerTrainer(V1Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Accumulation is handled by Trainer with model_accepts_loss_kwargs=False.
        loss, output, _, _ = answer_forward(model, inputs, s4=getattr(self, "s4", None))
        return (loss, output) if return_outputs else loss


class V1AuditCallback(TrainerCallback):
    def __init__(self, output_dir: Path, processor, save_epochs: tuple[int, ...]) -> None:
        self.output_dir = output_dir
        self.processor = processor
        self.save_epochs = frozenset(save_epochs)
        self.step_path = output_dir / "v1_diagnostics.jsonl"

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        model = kwargs["model"]
        groups = model.trainable_parameter_groups()
        row = {"step": int(state.global_step), "epoch": float(state.epoch or 0)}
        for name, parameters in groups.items():
            grads = [p.grad.detach().float() for p in parameters if p.grad is not None]
            if len(grads) != len(parameters) or not all(bool(torch.isfinite(g).all()) for g in grads):
                raise FloatingPointError(f"V1 missing/nonfinite gradient in {name}")
            row[f"{name}_grad_norm"] = math.sqrt(sum(float(g.square().sum()) for g in grads))
        row.update({key: float(value.float()) for key, value in model.debug_context.items()})
        # These are actual scheduler-adjusted LRs and post-global-clip gradients.
        for group in kwargs["optimizer"].param_groups:
            name = group["group_name"]
            row[f"optimizer_{name}_lr"] = float(group["lr"])
            row[f"optimizer_{name}_grad_norm_post_clip"] = math.sqrt(sum(
                float(p.grad.detach().float().square().sum())
                for p in group["params"] if p.grad is not None
            ))
        if (getattr(model, "ablation_mode", None) == "v18_private"
                and model.init_seed in (45, 46)
                and (self.output_dir.parent / "SKIP_2").is_file()):
            print(f"[W3_SKIP_2] seed={model.init_seed} step={state.global_step}", flush=True)
            raise SystemExit(42)
        if int(state.global_step) % 20 == 0:
            if any(hasattr(model,k) for k in ("write_head","value_variant","wg_variant")) and (self.output_dir.parent / "STOP").exists():
                print("[D_STOP] suite stop requested", flush=True)
                raise SystemExit(130)
            if "map_logit_scales" in groups:
                for layer, grad in zip(model.selection_layers, model.map_logit_scales.grad.tolist()):
                    row[f"map{layer}_log_scale_grad_post_clip"] = grad
            with self.step_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print("[V1_DIAGNOSTICS] " + json.dumps(row, ensure_ascii=False))
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(round(float(state.epoch or 0)))
        if state.is_world_process_zero and epoch in self.save_epochs:
            checkpoint = self.output_dir / "checkpoints" / f"epoch_{epoch}"
            kwargs["model"].save_v1(checkpoint)
            self.processor.save_pretrained(checkpoint)
            print(f"[V1_EPOCH_CHECKPOINT] epoch={epoch} path={checkpoint}")
        return control


def real_batch_preflight(
    model, dataset, collator, output_dir: Path, batch_size: int = 2,
    *, answer_90_10: bool = False,
) -> None:
    """Fail before training if the actual image/question batch cannot train V1."""
    if batch_size < 1 or len(dataset) < batch_size:
        raise ValueError(
            f"Invalid real-batch preflight size={batch_size} dataset={len(dataset)}"
        )
    batch = collator([dataset[index] for index in range(batch_size)])
    device = next(model.base_model.parameters()).device
    moved = {
        key: value.to(device=device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype)
        for key, value in batch.items()
    }
    alpha_calibration = None
    if hasattr(model, "calibrate_alpha_from_first_batch"):
        alpha_calibration = model.calibrate_alpha_from_first_batch(moved)
    model.train()
    if getattr(model,"ablation_mode",None) == "c_image_only":
        model.diagnostic_probe = {}
        model.diagnostic_capture_features = True
    loss_audit = {}
    if answer_90_10:
        loss, output, body, stop = answer_forward(model, moved, s4=getattr(dataset, "s4", None))
        loss_audit = {"answer_ce": float(body), "stop_ce": float(stop),
                      "answer_lengths": (moved["labels"].ne(-100).sum(1) - 1).tolist()}
    else:
        output = model(**moved)
        loss = output.loss
    if loss is None or not bool(torch.isfinite(loss)):
        raise RuntimeError("V1 real batch has missing/nonfinite loss")
    loss.backward()
    groups = model.trainable_parameter_groups()
    grad_norms = {}
    for name, parameters in groups.items():
        grads = [p.grad for p in parameters]
        if any(g is None or not bool(torch.isfinite(g).all()) for g in grads):
            raise RuntimeError(f"V1 real batch lacks finite {name} gradients")
        grad_norms[name] = math.sqrt(sum(float(g.float().square().sum()) for g in grads))
        if grad_norms[name] <= 0:
            raise RuntimeError(f"V1 real batch has inactive {name} branch")
    required = (
        "text_projection.weight", "question_depthwise.weight", "question_pointwise.weight",
        "question_pool.weight", "layer_gate.weight",
    ) + tuple(
        f"{prefix}.{i}.weight" for prefix in ("query_heads", "key_heads")
        for i in range(len(model.query_heads) if getattr(model, "single17", False) else 3)
    )
    if "map_logit_scales" in groups:
        required += ("map_logit_scales",)
    if hasattr(model, "visual_pool_gamma"):
        required += ("visual_pool_gamma",)
    if hasattr(model, "reference_queries"):
        required += ("reference_queries",)
    if hasattr(model, "match_heads"):
        required += tuple(f"match_heads.{i}.{part}.weight" for i in range(3)
                          for part in ("key", "question", "score"))
    if "alpha" in groups:
        required += ("alpha",) + tuple(f"value_norms.{i}.weight" for i in range(3))
    else:
        required += ("prefix_output.weight",)
        head = getattr(model, "write_head", None)
        if head in ("d1", "d3"):
            # D3 up-projection starts at zero, so down gradients start at zero.
            suffix = "weight" if head == "d1" else "1.weight"
            required += ("value_blocks.shared.weight",) + tuple(
                f"value_blocks.private.{i}.{suffix}" for i in range(3))
        else:
            required += tuple(f"value_blocks.{i}.weight" for i in range(3))
        if head == "d2":
            required += ("interaction.2.weight",)
    mode = getattr(model, "ablation_mode", None)
    if mode == "c_static":
        required = ("p20", "visual_s8", "visual_av10")
    elif mode == "v18_private":
        required += ("visual_s8", "visual_av10") + tuple(
            f"visual_deep_{rate}_prompts.{slot}" for rate in ("low", "high") for slot in (0, 1)
        )
    elif mode in ("c_qmap", *READ_EXTRA):
        required = tuple(name for name in required if not name.startswith("query_heads.")) + tuple(
            f"query_heads.{i}.query" for i in range(3)
        )
    elif mode == "c_gate":
        required = tuple(n for n in required if n != "layer_gate.weight") + ("layer_gate.logits",)
    elif mode == "c_image_only":
        required = tuple(name for name in required if not name.startswith(
            ("text_projection.","question_","layer_gate.","query_heads."))) + (
            "layer_gate.logits",) + tuple(f"query_heads.{i}.query" for i in range(3))
    if mode in READ_EXTRA:
        active_head = "gate" if mode == "r1" else "up"
        required += tuple(f"question_reads.{i}.{active_head}.weight" for i in range(3))
    if hasattr(model, "gate_pool"):
        required += ("gate_pool.weight",)
    inactive = [name for name in required if model.first_backward_gradients.get(name, 0) <= 0]
    if inactive:
        raise RuntimeError(f"V1 real batch inactive parameters: {inactive}")
    path_audit = None
    if mode:
        path_audit = {"ablation_mode": mode, "native_embeddings_unchanged": model.last_injection_audit["native_embeddings_unchanged"]}
        if mode == "c_static":
            from slake.visual_selection_prefix_ablation import DYNAMIC_MODULES
            if any(hasattr(model, name) for name in DYNAMIC_MODULES):
                raise RuntimeError("C-static retains a dynamic module")
            if float(model.debug_context["offset_rms"]) != 0:
                raise RuntimeError("C-static applied a conditional offset")
            path_audit["dynamic_modules_absent_and_offset_zero"] = True
        elif mode in ("c_qmap", *READ_EXTRA):
            for head in model.query_heads:
                zeros = head.query.new_zeros((2, 128), requires_grad=True)
                if not torch.equal(head(zeros), head(zeros + 1)):
                    raise RuntimeError("C-qmap query depends on question content")
                if torch.autograd.grad(head(zeros).sum(), zeros, allow_unused=True)[0] is not None:
                    raise RuntimeError("C-qmap retains question-to-query gradient")
            path_audit["question_to_map_query_disconnected"] = True
            path_audit["question_layer_gate_gradient_positive"] = model.first_backward_gradients["layer_gate.weight"] > 0
        elif mode == "c_gate":
            u = model.layer_gate.logits.new_zeros((2, 128), requires_grad=True)
            if not torch.equal(model.layer_gate(u), model.layer_gate(u + 1)) or (
                torch.autograd.grad(model.layer_gate(u).sum(), u, allow_unused=True)[0] is not None
            ):
                raise RuntimeError("C-gate retains question-to-gate dependency")
            path_audit["question_to_layer_gate_disconnected"] = True
        elif mode == "c_image_only":
            from slake.visual_selection_prefix_ablation import QUESTION_MODULES
            if any(hasattr(model,name) for name in QUESTION_MODULES):
                raise RuntimeError("Image-only retained a question encoder")
            model.diagnostic_condition_features = {
                k:v.to(device=device) for k,v in model.diagnostic_probe["features"].items()}
            if torch.equal(moved["question_source_ids"],moved["question_source_ids"].flip(0)):
                raise RuntimeError("Image-only preflight needs two distinct real questions")
            with torch.no_grad():
                q,valid = model._question_embeddings(moved["question_source_ids"],moved["question_source_mask"])
                a,_ = model._condition(q,valid,moved["image_grid_thw"])
                b,_ = model._condition(q.flip(0),valid.flip(0),moved["image_grid_thw"])
                error = float((model._prefix_shift(a)-model._prefix_shift(b)).abs().max())
            model.diagnostic_condition_features = None
            model.diagnostic_probe = None
            model.diagnostic_capture_features = False
            if error != 0:
                raise RuntimeError(f"Image-only offset depends on question: {error}")
            path_audit.update(question_encoder_absent=True,same_image_swapped_questions_offset_max_error=error)
        elif mode == "v18_private":
            path_audit.update(visual_prompt_layers=[5, 11, 17], tokens_per_layer=[8, 10],
                              independent_prompt_gradients_positive=True)
        elif mode == "c_no_visual":
            if hasattr(model, "visual_s8") or hasattr(model, "visual_av10") or not model.skip_visual_prompt:
                raise RuntimeError("C-noVisual retains visual Prompt injection")
            path_audit["visual_prompt_parameters_absent_and_injection_bypassed"] = True
    audit = {
        "loss": float(loss.detach()), **loss_audit, "parameter_counts": model._audit_parameters(),
        "batch_size": batch_size,
        "group_gradient_norms": grad_norms,
        "parameter_gradient_norms": model.first_backward_gradients,
        "forward": model.first_batch_diagnostics,
        "injection": model.last_injection_audit,
        "alpha_calibration": alpha_calibration,
        "question_policy": "independent_raw_question_ids_no_prefill_write_mapping",
        "ablation_path_audit": path_audit,
    }
    with (output_dir / "v1_real_batch_preflight.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    print("[V1_REAL_BATCH_PREFLIGHT] " + json.dumps(audit, ensure_ascii=False))
    model.zero_grad(set_to_none=True)


def v1b_generation_roundtrip_preflight(
    model, processor, data_root: Path, cache_dir: Path, output_dir: Path,
    *, dataset_name: str = "pathvqa",
) -> None:
    """Verify one prefix prefill, KV reuse, and checkpoint reload."""
    is_v20 = isinstance(model,VisualSelectionPrefixV20Model)
    standard_prefix = bool(getattr(model,"ablation_mode",None)) or is_v20
    if dataset_name in COUNTS:
        store = CrossStore(data_root, dataset_name, "train")
        row = store.samples[0]
        image = store.load_image(row)
        prompt = row["question"]
    elif dataset_name == "slake":
        from PIL import Image
        row = next(x for x in json.loads((data_root/"train.json").read_text(encoding="utf-8"))
                   if x["q_lang"] == "en" and x["answer"].strip())
        row["question_id"] = row["qid"]
        with Image.open(data_root/"imgs"/row["img_name"]) as source:
            image = source.convert("RGB")
        prompt = row["question"].strip()
    elif dataset_name == "rsvqa_lr":
        from RSVQA.data import load_rsvqa_lr_split
        from RSVQA.prompts import build_prompt as build_rsvqa_prompt
        from PIL import Image
        records, _ = load_rsvqa_lr_split(data_root, "train", require_images=True,
                                       enforce_official_counts=True)
        row = records[0]
        image = Image.open(row["image_path"]).convert("RGB")
        prompt = build_rsvqa_prompt(row)
    else:
        store = PathVQAParquetStore(data_root, "train" if is_v20 else "validation", cache_dir=cache_dir)
        row = dict(store.samples[0])
        image = store.load_image(row)
        prompt = build_prompt(str(row["question"]), None)
    try:
        interface = VisualSelectionPrefixInterface.__new__(VisualSelectionPrefixInterface)
        interface.processor = processor
        inputs = interface.prepare_inputs(
            image, prompt, question=str(row["question"]),
        )
    finally:
        image.close()
    native_length = int(inputs["input_ids"].shape[1])
    device = next(model.base_model.parameters()).device
    moved = {
        key: value.to(
            device=device,
            dtype=torch.bfloat16 if value.is_floating_point() else value.dtype,
        )
        for key, value in inputs.items()
    }
    old_cache = model.base_model.config.use_cache
    was_training = model.training
    model.base_model.config.use_cache = True
    model.eval()
    try:
        def greedy():
            before = model.diagnostic_prefill_calls
            with torch.inference_mode():
                output = model.generate(
                    **moved, max_new_tokens=8, do_sample=False, use_cache=True,
                )
            if model.diagnostic_prefill_calls - before != 1:
                raise RuntimeError("V1 prefix did not inject exactly once during cached generation")
            prefix_tokens = 20 if standard_prefix else TOTAL_PREFIX_TOKENS
            return output[:, native_length + prefix_tokens:].detach().cpu()

        first = greedy()
        checkpoint = output_dir / ("preflight_v20_roundtrip" if is_v20 else "preflight_ablation_roundtrip" if standard_prefix else "preflight_v1b_roundtrip")
        model.save_v1(checkpoint)
        with torch.no_grad():
            model.p20[0, 0].add_(1.0)
        model.load_v1(checkpoint)
        second = greedy()
        if not torch.equal(first, second):
            raise RuntimeError("V1 prefix save/reload changed greedy generation")
    finally:
        model.base_model.config.use_cache = old_cache
        model.train(was_training)
    report = {
        "question_id": row["question_id"],
        "prefix_tokens": 20 if standard_prefix else TOTAL_PREFIX_TOKENS,
        "layout": "P20_then_native_chat" if standard_prefix else "P20_then_one_evidence_then_native_chat",
        "single_prefill_injection": True,
        "kv_cache_reused_without_reinjection": True,
        "roundtrip_equal": True,
        "generated_tokens": first[0].tolist(),
    }
    report_name = "v20_generation_preflight.json" if is_v20 else "ablation_generation_preflight.json" if standard_prefix else "v1b_generation_preflight.json"
    with (output_dir / report_name).open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    label = "V20_GENERATION_PREFLIGHT" if is_v20 else "C_ABLATION_GENERATION_PREFLIGHT" if standard_prefix else "V1B_GENERATION_PREFLIGHT"
    print(f"[{label}] " + json.dumps(report, ensure_ascii=False), flush=True)


def construct_with_v0_initialization_audit(
    base, seed: int, output_dir: Path, *, visual_prompt_mode: str = "split18",
    cosine_qk: bool = False, w3_read_layout: str | None = None,
):
    """Compare every shared trainable tensor against fresh same-seed V0."""
    if visual_prompt_mode in ABLATION_CLASSES:
        model = ABLATION_CLASSES[visual_prompt_mode](base, init_seed=seed)
        with (output_dir / "v1_shared_initialization_audit.json").open("w", encoding="utf-8") as handle:
            json.dump(model.initialization_audit, handle, indent=2)
        print("[V1_SHARED_INITIALIZATION_AUDIT] " + json.dumps(model.initialization_audit))
        return model
    if visual_prompt_mode in {"deep5_l16_23", "deep20_split_lr_l16_23", "v20"} and len(base.model.visual.blocks) != 24:
        raise ValueError(
            "This experiment requires exactly 24 visual blocks before any "
            f"experiment modules are constructed; found {len(base.model.visual.blocks)}"
        )
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    reference = (
        VisualSelectionPrefixModel(base, init_seed=seed)
        if visual_prompt_mode in ("evidence_token","v20")
        else VisualSelectionOffsetModel(base, init_seed=seed)
    )
    common = {
        name: parameter.detach().cpu().clone()
        for name, parameter in reference.named_parameters()
        if parameter.requires_grad
        and (
            visual_prompt_mode in ("evidence_token","v20")
            or not name.startswith(("offset_down.", "offset_up."))
        )
    }
    base.model.visual.blocks[17] = base.model.visual.blocks[17].block
    torch.random.set_rng_state(cpu_rng)
    if cuda_rng:
        torch.cuda.set_rng_state_all(cuda_rng)
    model_classes = {
        "split18": VisualSelectionPrefixModel,
        "v20": VisualSelectionPrefixV20Model,
        "direct_summary": VisualSelectionPrefixDirectModel,
        "evidence_token": VisualSelectionPrefixEvidenceModel,
        "unified20": VisualSelectionPrefixVisual20Model,
        "deep5_l16_23": VisualSelectionPrefixDeep5Model,
        "deep20_split_lr_l16_23": VisualSelectionPrefixDeep20SplitLRModel,
    }
    model_class = model_classes[visual_prompt_mode]
    options = {"cosine_qk": True} if cosine_qk else {}
    if w3_read_layout is not None:
        options["w3_read_layout"] = w3_read_layout
    model = model_class(base, init_seed=seed, **options)
    actual = {
        name: parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and (visual_prompt_mode in ("evidence_token","v20") or not name.startswith("prefix_output."))
        and name != "alpha"
        and name != "map_logit_scales"
        and name != "visual_prompt20"
        and not name.startswith("visual_deep_prompts.")
        and not name.startswith("visual_deep_low_prompts.")
        and not name.startswith("visual_deep_high_prompts.")
    }
    visual_prompt_audit = None
    if visual_prompt_mode == "direct_summary":
        for name in tuple(common):
            if name.startswith("value_blocks."):
                common.pop(name)
        visual_prompt_audit = {
            "layout": "unchanged_split18",
            "removed": ["value_blocks", "prefix_output"],
            "added": "scalar_alpha_calibrated_on_first_train_batch",
        }
    elif visual_prompt_mode == "unified20":
        expected_visual18 = torch.cat(
            (common.pop("visual_s8"), common.pop("visual_av10")), dim=0,
        )
        if not torch.equal(expected_visual18, model.visual_prompt20[:18].detach().cpu()):
            raise RuntimeError("V1 Visual20 first18 rows differ from baseline S8+Av10 initialization")
        visual_prompt_audit = {
            "first18_equal_to_baseline_s8_av10": True,
            "extra_rows": 2,
            "extra_rng": "private_cpu_generator",
            "global_rng_unchanged": True,
        }
    elif visual_prompt_mode == "deep5_l16_23":
        common.pop("visual_s8")
        common.pop("visual_av10")
        visual_prompt_audit = {
            "backbone_blocks": len(base.model.visual.blocks),
            "layers": list(DEEP_VISUAL_LAYERS),
            "tokens_per_layer": DEEP_VISUAL_TOKENS_PER_LAYER,
            "parameter_count": sum(
                parameter.numel() for parameter in model.visual_deep_prompts
            ),
            "independent_per_layer": True,
            "lifetime": "single_block_insert_then_remove",
            "extra_rng": "private_cpu_generator",
            "global_rng_unchanged": True,
        }
    elif visual_prompt_mode == "deep20_split_lr_l16_23":
        common.pop("visual_s8")
        common.pop("visual_av10")
        visual_prompt_audit = {
            "backbone_blocks": len(base.model.visual.blocks),
            "layers": list(DEEP_VISUAL_LAYERS),
            "tokens_per_group_per_layer": DEEP_VISUAL_TOKENS_PER_GROUP,
            "prompt_order": "low10_then_high10",
            "low_parameter_count": sum(
                parameter.numel() for parameter in model.visual_deep_low_prompts
            ),
            "high_parameter_count": sum(
                parameter.numel() for parameter in model.visual_deep_high_prompts
            ),
            "independent_per_layer_and_group": True,
            "lifetime": "single_block_insert_then_remove",
            "extra_rng": "private_cpu_generator",
            "global_rng_unchanged": True,
        }
    if set(common) != set(actual):
        raise RuntimeError(f"V1/V0 common initialization names differ: {set(common) ^ set(actual)}")
    mismatches = [
        name for name, expected in common.items()
        if not torch.equal(expected, actual[name].detach().cpu())
    ]
    if mismatches:
        raise RuntimeError(f"V1/V0 common initial values differ: {mismatches}")
    audit = {
        "reference": (
            f"fresh_V1_seed{seed}" if visual_prompt_mode in ("evidence_token","v20")
            else f"fresh_V0_seed{seed}"
        ), "equal": True,
        "tensor_count": len(common), "visual_prompt_mode": visual_prompt_mode,
        "visual_prompt": visual_prompt_audit,
        **({"cosine_qk": model.cosine_config()} if cosine_qk else {}),
    }
    with (output_dir / "v1_shared_initialization_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    print("[V1_SHARED_INITIALIZATION_AUDIT] " + json.dumps(audit))
    return model


def parse_training_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("pathvqa", "slake", "rsvqa_lr", *COUNTS), default="pathvqa"
    )
    parser.add_argument("--model-path", type=Path, default=Path("/root/autodl-tmp/model"))
    parser.add_argument("--data-root", type=Path, default=Path("/root/autodl-tmp/dataset/pathVQA"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--model-seed", type=int, default=44)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--save-epochs", type=int, nargs="+")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument(
        "--visual-prompt-mode",
        choices=(
            "split18", "unified20", "deep5_l16_23",
            "deep20_split_lr_l16_23", "direct_summary", "evidence_token",
            "c_static", "v20", *W3_ABLATIONS,
        ),
        default="split18",
    )
    parser.add_argument(
        "--visual-av10-learning-rate", type=float, choices=(3e-5, 1e-4), default=1e-4,
        help="Av10 optimizer LR for the original split18 layout; S8 remains 3e-5",
    )
    parser.add_argument("--correct-loss-accumulation", action="store_true",
                        help="Use Trainer's equal-microbatch mean loss scaling; guarded by the read-only audit launcher")
    parser.add_argument("--answer-90-10", action="store_true",
                        help="PathVQA split18: per-example mean answer CE (90%%) and im_end CE (10%%)")
    parser.add_argument("--cosine-qk", action="store_true",
                        help="PathVQA split18: cosine patch scores with one learned scale per layer")
    parser.add_argument("--write-head", choices=tuple(TOTALS))
    parser.add_argument("--value-variant", choices=tuple(VALUE_TOTALS))
    parser.add_argument("--wg-variant", choices=tuple(WG_TOTALS))
    parser.add_argument("--token-reading", choices=("a1", "a2"))
    parser.add_argument("--s4", choices=("a", "b"))
    parser.add_argument("--single17", action="store_true")
    parser.add_argument("--triple17", action="store_true")
    parser.add_argument("--w3-read-layout", choices=tuple(W3_READ_LAYOUTS))
    parser.add_argument("--w3-screen", choices=tuple(W3_SCREENS),
                        help="H4 question width, H2 text prefix length or H3 visual prompt length")
    parser.add_argument("--w3-block-width", type=int, choices=tuple(W3_WIDTH_TOTALS),
                        help="H5: change W3 read and write width per branch")
    parser.add_argument("--w3-short-schedule", choices=("A", "B"),
                        help="PathVQA W3 budget study: linear or delayed dynamic decay")
    parser.add_argument("--slake-english", action="store_true")
    parser.add_argument("--spatial-reading", choices=tuple(SPATIAL_EXTRA))
    parser.add_argument("--w3-native-supervision", action="store_true",
                        help="Use the original token-mean loss for the W3 control")
    heads = parser.add_mutually_exclusive_group()
    heads.add_argument("--w3-h1-lr", type=float, choices=(1e-4, 2e-4, 3e-4, 5e-4),
                       help="PathVQA or SLAKE-English W3: shared LR for visual projections and output head")
    heads.add_argument("--read-write-learning-rate", type=float, choices=(1e-4, 3e-4), default=1e-4,
                       help="Shared base LR for value_blocks and prefix_output")
    heads.add_argument("--head-learning-rates", type=float, nargs=2, metavar=("READ", "WRITE"),
                       choices=(1e-4, 3e-4), help="Separate value_blocks and prefix_output base LRs")
    args = parser.parse_args(argv)
    slake_native = (args.dataset == "slake" and args.slake_english
                    and args.w3_native_supervision and args.w3_h1_lr is not None)
    if args.w3_h1_lr is not None:
        if (not (args.dataset == "pathvqa" or (args.dataset == "slake" and args.slake_english))
                or args.wg_variant != "w3" or not (args.answer_90_10 or slake_native)
                or args.visual_prompt_mode != "split18" or args.visual_av10_learning_rate != 1e-4
                or args.w3_block_width or args.single17 or args.triple17 or args.w3_read_layout
                or args.s4 or args.token_reading or args.spatial_reading or args.w3_short_schedule
                or (args.epochs, args.batch_size, args.gradient_accumulation) != (5, 2, 16)):
            parser.error("--w3-h1-lr requires standard W3, five epochs, batch 2x16 and 90/10 or SLAKE-English native loss")
        args.read_write_learning_rate = args.w3_h1_lr
    if args.visual_prompt_mode in (*READ_EXTRA, "v18_private") and not (
        args.dataset == "pathvqa" and args.wg_variant == "w3" and args.answer_90_10
    ):
        parser.error("This visual mode requires PathVQA W3 with 90/10")
    if args.dataset in COUNTS and not (
        args.wg_variant == "w3" and args.answer_90_10 and not args.spatial_reading
        and not args.token_reading and args.visual_prompt_mode in ("split18", "c_qmap")
    ):
        parser.error("Cross-domain runs require plain W3 or W3 C-qmap with 90/10")
    if args.w3_read_layout and args.triple17:
        parser.error("--w3-read-layout and --triple17 are mutually exclusive")
    if (args.triple17 or args.w3_read_layout) and not (
        args.dataset == "pathvqa" and args.wg_variant == "w3" and args.answer_90_10
        and args.visual_prompt_mode == "split18" and not args.single17 and not args.s4
        and not args.spatial_reading and not args.token_reading
    ):
        parser.error("Three-head layer controls require plain PathVQA W3 with 90/10")
    if args.single17 and not (
        args.dataset == "pathvqa" and args.wg_variant == "w3" and args.answer_90_10
        and args.visual_prompt_mode in ("split18", "c_gate") and not args.spatial_reading
        and (not args.token_reading or args.token_reading == "a1")
    ):
        parser.error("--single17 requires PathVQA W3 or W3 A1 with 90/10")
    if args.slake_english and not (
        args.dataset == "slake" and args.wg_variant == "w3" and (args.answer_90_10 or slake_native)
        and ((args.visual_prompt_mode == "split18" and args.w3_h1_lr is not None)
             or (args.visual_prompt_mode == "split18" and args.token_reading == "a1")
             or (args.visual_prompt_mode == "c_qmap" and not args.token_reading))
    ):
        parser.error("--slake-english requires W3 H1, A1 or C-qmap with an explicit supervision policy")
    if args.spatial_reading and (args.token_reading or args.wg_variant != "w3"
                                 or args.visual_prompt_mode != "split18" or not args.answer_90_10):
        parser.error("--spatial-reading requires W3 split18 90/10 without token reading")
    if args.token_reading and (args.wg_variant != "w3" or args.visual_prompt_mode != "split18"
                               or not args.answer_90_10):
        parser.error("--token-reading requires W3 split18 with --answer-90-10")
    if args.w3_native_supervision and (
        args.wg_variant != "w3" or args.answer_90_10 or (args.dataset != "pathvqa" and not slake_native)
        or args.visual_prompt_mode != "split18" or not args.correct_loss_accumulation
    ):
        parser.error("--w3-native-supervision requires PathVQA or SLAKE-English W3 split18, corrected accumulation and no --answer-90-10")
    if args.wg_variant and (args.write_head or args.cosine_qk or args.value_variant
                            or not (args.answer_90_10 or args.w3_native_supervision)
                            or args.head_learning_rates
                            or (args.w3_h1_lr is None and args.read_write_learning_rate != 3e-4)):
        parser.error("WG requires explicit supervision, original attention and shared LR 3e-4 or W3 H1")
    if args.value_variant and (args.write_head or args.cosine_qk or not args.answer_90_10
                               or args.head_learning_rates or args.read_write_learning_rate != 3e-4):
        parser.error("E variants require stage-one 90/10, original attention and shared LR 3e-4")
    if args.write_head and (args.cosine_qk or not args.answer_90_10 or
                            args.head_learning_rates or args.read_write_learning_rate != 3e-4):
        parser.error("D heads require stage-one 90/10, original attention and shared LR 3e-4")
    if args.cosine_qk and (args.dataset != "pathvqa" or args.visual_prompt_mode != "split18"):
        parser.error("--cosine-qk requires PathVQA split18")
    head_config = {"read_write_learning_rate": args.read_write_learning_rate}
    if args.head_learning_rates is not None:
        if args.dataset != "pathvqa" or args.visual_prompt_mode != "split18":
            parser.error("--head-learning-rates requires PathVQA split18")
        head_config = {"value_projection_learning_rate": args.head_learning_rates[0],
                       "prefix_output_learning_rate": args.head_learning_rates[1]}
    w3_ablation = args.wg_variant == "w3" and args.visual_prompt_mode in W3_ABLATIONS
    if args.answer_90_10 and ((args.dataset not in {"pathvqa", *COUNTS} and not args.slake_english)
                              or not (args.visual_prompt_mode == "split18" or w3_ablation)
                              or not args.correct_loss_accumulation):
        parser.error("--answer-90-10 requires a supported dataset and corrected accumulation")
    loss_policy = ({"answer_mean": ANSWER_WEIGHT, "im_end": STOP_WEIGHT,
                    "template_newlines": 0, "reduction": "mean_per_example"}
                   if args.answer_90_10 else "native_token_mean")
    if args.s4:
        if (args.dataset != "pathvqa" or args.wg_variant != "w3" or args.visual_prompt_mode != "split18"
                or not args.answer_90_10 or args.single17 or args.token_reading or args.spatial_reading):
            parser.error("--s4 requires plain PathVQA W3 with --answer-90-10")
        loss_policy["s4"] = ({"variant":"a", "first_weight":2, "renormalize":True} if args.s4=="a"
                             else {"variant":"b", "margin":1.0, "lambda":0.1, "open_only":True})
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size <= 0 or args.gradient_accumulation <= 0:
        raise ValueError("--batch-size and --gradient-accumulation must be positive")
    save_epochs = tuple(sorted(set(args.save_epochs or [args.epochs])))
    if args.w3_screen and (
        args.dataset != "pathvqa" or args.wg_variant != "w3" or not args.answer_90_10
        or args.visual_prompt_mode != "split18" or args.visual_av10_learning_rate != 1e-4
        or args.w3_h1_lr or args.w3_block_width or args.single17 or args.triple17
        or args.w3_read_layout or args.s4 or args.spatial_reading or args.token_reading
        or args.w3_short_schedule or (args.epochs, args.batch_size, args.gradient_accumulation) != (5, 2, 16)
        or save_epochs != (3, 4, 5)
    ):
        parser.error("--w3-screen requires standard PathVQA W3 90/10, five epochs, batch 2x16, save 3/4/5")
    if args.w3_block_width is not None and (
        args.dataset != "pathvqa" or args.wg_variant != "w3" or not args.answer_90_10
        or args.visual_prompt_mode != "split18" or args.visual_av10_learning_rate != 1e-4
        or args.single17 or args.triple17 or args.w3_read_layout or args.s4
        or args.spatial_reading or args.token_reading or args.w3_short_schedule
    ):
        parser.error("--w3-block-width requires plain PathVQA W3 with 90/10 supervision")
    if args.w3_short_schedule and (
        args.wg_variant != "w3" or args.dataset != "pathvqa" or not args.answer_90_10
        or args.visual_prompt_mode != "split18" or args.visual_av10_learning_rate != 1e-4
        or args.epochs not in (2, 3) or save_epochs != tuple(range(1, args.epochs + 1))
        or (args.batch_size, args.gradient_accumulation) != (2, 16)
        or args.single17 or args.triple17 or args.w3_read_layout or args.s4
        or args.spatial_reading or args.token_reading
    ):
        parser.error("--w3-short-schedule requires plain PathVQA W3 90/10, batch 2x16, "
                     "2 or 3 epochs with all checkpoints saved")
    if any(epoch <= 0 or epoch > args.epochs for epoch in save_epochs):
        raise ValueError(f"save epochs must be within [1,{args.epochs}]: {save_epochs}")
    if args.visual_prompt_mode != "split18" and args.visual_av10_learning_rate != 1e-4:
        raise ValueError("--visual-av10-learning-rate only applies to split18")
    read_write_modes = {"split18", "evidence_token", *W3_ABLATIONS}
    if args.read_write_learning_rate != 1e-4 and args.visual_prompt_mode not in read_write_modes:
        raise ValueError("--read-write-learning-rate requires the complete V1 read/write head")
    return args, head_config, loss_policy, save_epochs


def main() -> int:
    args, head_config, loss_policy, save_epochs = parse_training_args()
    print("[V1_RUNTIME] " + json.dumps({
        "experiment": args.experiment_name,
        "dataset": args.dataset,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                     text=True, check=False).stdout.strip(),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "accelerate": importlib.metadata.version("accelerate"),
        "correct_loss_accumulation": args.correct_loss_accumulation,
        "cosine_qk": args.cosine_qk,
        "write_head": "d2" if args.value_variant == "e0b" else args.write_head,
        "value_variant": args.value_variant,
        "wg_variant": args.wg_variant,
        "token_reading": args.token_reading,
        "single17": args.single17, "triple17": args.triple17, "slake_english": args.slake_english,
        "w3_read_layout": args.w3_read_layout,
        "w3_short_schedule": args.w3_short_schedule,
        "w3_screen": args.w3_screen,
        "w3_block_width": args.w3_block_width,
        "spatial_reading": args.spatial_reading,
        "loss_policy": loss_policy,
        "epochs": args.epochs,
        "save_epochs": save_epochs,
        "visual_prompt_mode": args.visual_prompt_mode,
        "visual_av10_learning_rate": args.visual_av10_learning_rate,
        **head_config,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "effective_batch_size": args.batch_size * args.gradient_accumulation,
    }, sort_keys=True), flush=True)
    seed, data_seed = args.model_seed, 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(str(args.model_path), trust_remote_code=True)
    base = AutoModelForImageTextToText.from_pretrained(
        str(args.model_path), torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )
    base.config.use_cache = False
    model = construct_with_v0_initialization_audit(
        base, seed, args.output_dir, visual_prompt_mode=args.visual_prompt_mode,
        cosine_qk=args.cosine_qk, w3_read_layout=args.w3_read_layout,
    )
    if args.write_head:
        install_head(model, args.write_head)
    if args.value_variant:
        model.install_value_variant(args.value_variant)
    if args.wg_variant:
        model.install_wg(args.wg_variant)
    if args.w3_screen:
        model.install_w3_screen(args.w3_screen)
    if args.w3_block_width is not None:
        model.install_w3_width(args.w3_block_width)
    if args.token_reading:
        model.install_token_reading(args.token_reading)
    if args.single17:
        model.install_single17()
    if args.triple17:
        model.install_triple17()
    if args.spatial_reading:
        model.install_spatial_reading(args.spatial_reading)
    counts = model._audit_parameters()
    expected_trainable = {
        "split18": TOTALS.get(args.write_head, EXPECTED_TRAINABLE + (3 if args.cosine_qk else 0)),
        "v20": EXPECTED_TRAINABLE,
        "direct_summary": EXPECTED_TRAINABLE_DIRECT,
        "evidence_token": EXPECTED_TRAINABLE,
        "unified20": EXPECTED_TRAINABLE_VISUAL20,
        "deep5_l16_23": EXPECTED_TRAINABLE_DEEP5,
        "deep20_split_lr_l16_23": EXPECTED_TRAINABLE_DEEP20_SPLIT_LR,
        **EXPECTED_TOTALS,
    }[args.visual_prompt_mode]
    if args.value_variant:
        expected_trainable = VALUE_TOTALS[args.value_variant]
    if args.wg_variant and args.visual_prompt_mode == "split18":
        expected_trainable = WG_TOTALS[args.wg_variant]
        if args.w3_screen:
            expected_trainable = W3_SCREENS[args.w3_screen][2]
        if args.w3_block_width is not None:
            expected_trainable = W3_WIDTH_TOTALS[args.w3_block_width]
        expected_trainable += SPATIAL_EXTRA.get(args.spatial_reading, 0)
        if args.token_reading == "a2":
            expected_trainable += 3
    if args.single17:
        expected_trainable -= SINGLE17_REMOVED
    if sum(counts.values()) != expected_trainable:
        raise RuntimeError("V1 parameter total changed")
    if args.dataset in {"pathvqa", *COUNTS}:
        store = CrossStore(args.data_root, args.dataset, "train") if args.dataset in COUNTS else None
        source_dataset = PathVQADataset(
            processor=processor, data_root=args.data_root, split="train", store=store,
            ce_enabled=True, seed=data_seed, deterministic_sampling=True,
            max_length=2048,
        )
        base_collator = PathVQADataCollator(processor)
        dataset_name = args.dataset if store else "PathVQA"
        split_manifest = store.manifest if store else None
    elif args.dataset == "slake":
        split_manifest = args.data_root / "train.json"
        source_dataset = SLAKEDataset(
            processor=processor,
            questions_path=str(split_manifest),
            image_root=str(args.data_root / "imgs"),
            languages=("en",) if args.slake_english else None,
            base_types=None,
            splits=("train",),
            ce_enabled=True,
            seed=data_seed,
            deterministic_sampling=True,
            max_length=2048,
        )
        base_collator = SLAKEDataCollator(processor)
        dataset_name = "SLAKE"
    else:
        source_dataset = RSVQALRDataset(
            processor=processor,
            data_root=args.data_root,
            split="train",
            ce_enabled=True,
            seed=data_seed,
            deterministic_sampling=True,
            max_length=2048,
            enforce_official_counts=True,
        )
        base_collator = RSVQADataCollator(processor)
        dataset_name = "RSVQA-LR"
        split_manifest = Path(source_dataset.manifest["source_files"]["questions"])
    dataset = RawQuestionDataset(source_dataset, processor.tokenizer, answer_90_10=args.answer_90_10, s4=args.s4)
    languages = "en" if args.slake_english else "all"
    if args.slake_english and (len(dataset) != 4918 or any(r["language"] != "en" for r in source_dataset.data)):
        raise ValueError("Expected 4918 English SLAKE training examples with nonempty answers")
    collator = RawQuestionCollator(processor, base_collator=base_collator)
    print(
        f"[V1_DATASET] dataset={dataset_name} split=train languages={languages} "
        f"samples={len(dataset)} manifest={split_manifest} data_seed={data_seed}",
        flush=True,
    )
    # Preserve training RNG after the mandatory real-batch audit.
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    real_batch_preflight(
        model, dataset, collator, args.output_dir, batch_size=args.batch_size,
        answer_90_10=args.answer_90_10,
    )
    if args.visual_prompt_mode in ("evidence_token","v20") or args.visual_prompt_mode in ABLATION_CLASSES:
        if args.dataset not in {"pathvqa", "rsvqa_lr", *COUNTS} and not args.slake_english:
            raise ValueError("V1B generation roundtrip is defined only for PathVQA")
        v1b_generation_roundtrip_preflight(
            model, processor, args.data_root,
            args.cache_dir or (args.data_root / ".hf_cache"), args.output_dir,
            dataset_name=args.dataset,
        )
    torch.random.set_rng_state(cpu_rng)
    if cuda_rng:
        torch.cuda.set_rng_state_all(cuda_rng)
        torch.cuda.reset_peak_memory_stats()
    trainer_cls = AnswerTrainer if args.answer_90_10 else V1Trainer
    trainer = trainer_cls(
        model=model,
        visual_av10_learning_rate=args.visual_av10_learning_rate,
        read_write_learning_rate=args.read_write_learning_rate,
        head_learning_rates=args.head_learning_rates,
        args=TrainingArguments(
            output_dir=str(args.output_dir / "trainer"), num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            learning_rate=1e-4, weight_decay=0.0, warmup_ratio=0.03,
            lr_scheduler_type="linear", max_grad_norm=1.0, logging_steps=20,
            save_strategy="no", bf16=True, gradient_checkpointing=False,
            dataloader_num_workers=2, remove_unused_columns=False,
            report_to="none", seed=seed, data_seed=data_seed,
        ),
        train_dataset=dataset, data_collator=collator,
        processing_class=processor,
        callbacks=[V1AuditCallback(args.output_dir, processor, save_epochs)],
    )
    trainer.s4 = args.s4
    trainer.short_schedule = args.w3_short_schedule
    if args.correct_loss_accumulation:
        # Qwen's mean-token CE ignores num_items_in_batch. Let Trainer divide
        # each microbatch loss by the actual accumulation-window size.
        # Do not also divide manually or change Accelerate's accumulation.
        trainer.model_accepts_loss_kwargs = False
        if (
            trainer.model_accepts_loss_kwargs is not False
            or trainer.args.gradient_accumulation_steps != args.gradient_accumulation
            or trainer.accelerator.gradient_accumulation_steps != 1
        ):
            raise RuntimeError("V1 corrected accumulation runtime does not match the audited path")
    print(f"[V1_LOSS_ACCUMULATION] corrected={args.correct_loss_accumulation} "
          f"trainer_model_accepts_loss_kwargs={trainer.model_accepts_loss_kwargs} "
          f"trainer_steps={trainer.args.gradient_accumulation_steps} "
          f"accelerate_steps={trainer.accelerator.gradient_accumulation_steps}")
    result = trainer.train()
    missing_checkpoints = [
        str(args.output_dir / "checkpoints" / f"epoch_{epoch}")
        for epoch in save_epochs
        if not (args.output_dir / "checkpoints" / f"epoch_{epoch}").is_dir()
    ]
    if missing_checkpoints:
        raise RuntimeError(f"V1 requested checkpoints not saved: {missing_checkpoints}")
    checkpoint = args.output_dir / "checkpoints" / f"epoch_{args.epochs}"
    report = {
        "experiment": args.experiment_name,
        "method": getattr(model, "method_name", "visual_selection_prefix_p20_v1"),
        "dataset": dataset_name, "model_seed": seed, "data_seed": data_seed,
        "train_split": "train", "languages": languages, "training_examples": len(dataset),
        "single17": args.single17,
        "triple17": args.triple17,
        "w3_read_layout": args.w3_read_layout,
        "w3_block_width": args.w3_block_width,
        "w3_screen": args.w3_screen,
        "train_manifest": str(split_manifest) if split_manifest is not None else None,
        "loss_policy": loss_policy,
        "answer_supervision": (
            "raw_release_answer_evaluated_with_official_count_ranges"
            if args.dataset == "rsvqa_lr" else "dataset_native_answer"
        ),
        "question_prompt_policy": (
            "question_type_specific_short_answer_v1_with_raw_question_condition_source"
            if args.dataset == "rsvqa_lr" else "dataset_native"
        ),
        "epochs": args.epochs, "saved_epochs": list(save_epochs),
        **head_config,
        "visual_prompt_mode": args.visual_prompt_mode,
        "visual_av10_learning_rate": args.visual_av10_learning_rate,
        "trainable_parameters": counts,
        "total_trainable_parameters": sum(counts.values()),
        **({"cosine_qk": model.cosine_config()} if args.cosine_qk else {}),
        "train_metrics": result.metrics,
        "alpha_calibration": getattr(model, "alpha_calibration_audit", None),
        "ablation_mode": getattr(model, "ablation_mode", None),
        "ablation_initialization_audit": getattr(model, "initialization_audit", None),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        "preflight": str(args.output_dir / "v1_real_batch_preflight.json"),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=False,
        ).stdout.strip(),
        "runtime_versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "accelerate": importlib.metadata.version("accelerate"),
        },
        "trainer_model_accepts_loss_kwargs": trainer.model_accepts_loss_kwargs,
        "accelerator_gradient_accumulation_steps": trainer.accelerator.gradient_accumulation_steps,
        "loss_accumulation_protocol": (
            "equal_microbatch_mean_trainer_normalized" if args.correct_loss_accumulation
            else "original_unmodified_trainer_protocol"
        ),
        "optimizer": {
            "type": "AdamW", "weight_decay": 0.0, "betas": [0.9, 0.999],
            "eps": 1e-8, "scheduler": "w3_grouped" if args.w3_short_schedule == "B" else "linear",
            "warmup_ratio": None if args.w3_short_schedule == "B" else 0.03,
            **({"short_variant": args.w3_short_schedule, "group_schedule": trainer.short_plan}
               if args.w3_short_schedule else {}),
            "max_grad_norm": 1.0, "per_device_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation,
            "effective_batch_size": args.batch_size * args.gradient_accumulation,
            "group_learning_rates": trainer.configured_group_learning_rates,
        },
    }
    with (args.output_dir / "train_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    print(f"[V1_TRAIN_DONE] epochs={args.epochs} saved_epochs={save_epochs} "
          f"checkpoint={checkpoint} runtime={result.metrics.get('train_runtime')} "
          f"peak_gpu_bytes={report['peak_gpu_memory_bytes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
