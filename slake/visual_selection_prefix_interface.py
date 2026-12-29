"""PathVQA inference interface for V1 conditional P20."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from slake.visual_selection_prefix import CONFIG_NAME, COSINE_QK_METHOD, VisualSelectionPrefixModel
from slake.visual_selection_write_heads import METHODS, install_head
from slake.visual_selection_prefix_v20 import VisualSelectionPrefixV20Model
from slake.visual_selection_prefix_ablation import ABLATION_CLASSES
from slake.visual_selection_prefix_direct import VisualSelectionPrefixDirectModel
from slake.visual_selection_prefix_evidence import VisualSelectionPrefixEvidenceModel
from slake.visual_selection_prefix_visual20 import VisualSelectionPrefixVisual20Model
from slake.visual_selection_prefix_deep5 import VisualSelectionPrefixDeep5Model
from slake.visual_selection_prefix_deep20_split_lr import (
    VisualSelectionPrefixDeep20SplitLRModel,
)

try:
    from generation_timing import generate_with_timing
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "loraTest"))
    from generation_timing import generate_with_timing


class VisualSelectionPrefixInterface:
    requires_raw_question = True
    question_mask_policy = "independent_raw_question_ids_no_prefill_write_mapping"

    def __init__(self, checkpoint_path: str, base_model_path: str) -> None:
        checkpoint = Path(checkpoint_path)
        with (checkpoint / CONFIG_NAME).open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        self.processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
        base = AutoModelForImageTextToText.from_pretrained(
            base_model_path, torch_dtype=torch.bfloat16,
            device_map="auto", trust_remote_code=True,
        )
        method = config.get("method")
        if config.get("ablation_mode") in ABLATION_CLASSES:
            model_class = ABLATION_CLASSES[config["ablation_mode"]]
        elif method == VisualSelectionPrefixEvidenceModel.method_name:
            model_class = VisualSelectionPrefixEvidenceModel
        elif method == VisualSelectionPrefixDirectModel.method_name:
            model_class = VisualSelectionPrefixDirectModel
        elif method == VisualSelectionPrefixVisual20Model.method_name:
            model_class = VisualSelectionPrefixVisual20Model
        elif method == VisualSelectionPrefixDeep5Model.method_name:
            model_class = VisualSelectionPrefixDeep5Model
        elif method == VisualSelectionPrefixDeep20SplitLRModel.method_name:
            model_class = VisualSelectionPrefixDeep20SplitLRModel
        elif method == VisualSelectionPrefixV20Model.method_name:
            model_class = VisualSelectionPrefixV20Model
        else:
            model_class = VisualSelectionPrefixModel
        options = {"cosine_qk": True} if method == COSINE_QK_METHOD else {}
        if config.get("w3_read_layout"):
            options["w3_read_layout"] = config["w3_read_layout"]
        self.model = model_class(base, init_seed=int(config["init_seed"]), **options)
        from slake.visual_selection_prefix import VALUE_METHODS, WG_METHODS
        if "w3_screen" in config:
            self.model.install_wg(config["wg_variant"])
            self.model.install_w3_screen(config["w3_screen"])
        elif "w3_block_width" in config:
            width = config["w3_block_width"]
            if config["block_width"] != width or config["condition_width"] != 3 * width:
                raise ValueError("Inconsistent W3 projection width in checkpoint")
            self.model.install_wg(config["wg_variant"])
            self.model.install_w3_width(width)
        elif config.get("w3_read_layout"):
            self.model.install_wg(config["wg_variant"])
        elif config.get("spatial_reading"):
            self.model.install_wg(config["wg_variant"])
            self.model.install_spatial_reading(config["spatial_reading"])
        elif config.get("triple17"):
            self.model.install_wg(config["wg_variant"])
            self.model.install_triple17()
        elif config.get("single17") and not config.get("token_reading"):
            self.model.install_wg(config["wg_variant"])
            self.model.install_single17()
        elif config.get("token_reading"):
            self.model.install_wg(config["wg_variant"])
            self.model.install_token_reading(config["token_reading"])
            if config.get("single17"):
                self.model.install_single17()
        elif config.get("ablation_mode") and config.get("wg_variant"):
            self.model.install_wg(config["wg_variant"])
        elif method in WG_METHODS:
            self.model.install_wg(WG_METHODS[method])
        if method in VALUE_METHODS:
            self.model.install_value_variant(VALUE_METHODS[method])
        if method in METHODS:
            install_head(self.model, METHODS[method])
        self.model.load_v1(checkpoint)
        self.model.eval()
        self.prefix_tokens = int(config.get("prefix_tokens", 20))
        self.device = next(base.parameters()).device
        self.last_generation_timing = None
        print(f"[V1_INTERFACE] checkpoint={checkpoint} parameters={self.model._audit_parameters()}")

    def prepare_inputs(self, image: Image.Image, prompt: str, *, question: str):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt},
        ]}]
        formatted = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = dict(self.processor(images=image, text=formatted, return_tensors="pt"))
        question_ids = self.processor.tokenizer.encode(
            str(question).strip(), add_special_tokens=False,
        )
        if not question_ids:
            raise ValueError("V1 requires nonempty standalone raw question IDs")
        inputs["question_source_ids"] = torch.tensor(
            question_ids, dtype=inputs["input_ids"].dtype,
        ).unsqueeze(0)
        inputs["question_source_mask"] = torch.ones_like(
            inputs["question_source_ids"], dtype=torch.bool,
        )
        return inputs

    def infer(
        self, image: Image.Image, prompt: str, max_new_tokens: int = 32,
        temperature: float = 0.0, *, question: str,
    ) -> str:
        inputs = self.prepare_inputs(image, prompt, question=question)
        original_length = inputs["input_ids"].shape[1]
        moved = {
            key: value.to(
                device=self.device,
                dtype=torch.bfloat16 if value.is_floating_point() else value.dtype,
            ) if torch.is_tensor(value) else value
            for key, value in inputs.items()
        }
        kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0, "use_cache": True,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
        with torch.inference_mode():
            output, self.last_generation_timing = generate_with_timing(self.model, moved, kwargs)
        self.last_generation_timing["generated_token_count"] -= self.prefix_tokens
        generated = output[:, original_length + self.prefix_tokens:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
