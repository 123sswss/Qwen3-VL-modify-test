"""Exploratory short-answer validation on GQA-10K and EndoVis-18-VQLA."""
import argparse
import json
from pathlib import Path

COUNTS = {"gqa": {"train": 10000, "validation": 5000},
          "endovis": {"train": 9014, "validation": 2769}}


def normalize(text, dataset):
    text = text.casefold().strip().rstrip(".")
    if dataset == "endovis":
        text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.split())


class CrossStore:
    def __init__(self, root, dataset, split):
        self.split = split
        expected = COUNTS[dataset][split]
        name = split
        if dataset == "gqa":
            name = ("train" if split == "train" else "val") + "_balanced_questions"
        self.manifest = Path(root) / (name + ".json")
        data = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.samples = []
        for key, row in (data.items() if dataset == "gqa" else enumerate(data)):
            question = row["question"].strip()
            answer = row["answer"].strip()
            if dataset == "gqa":
                filename = f"images/{row['imageId']}.jpg"
                group = row["types"]["structural"]
            else:
                filename = row["image"]
                group = ("organ" if question.startswith("What organ") else
                         "location" if question.startswith("Where") else "state")
            path = Path(root) / filename
            if not question or not answer or not path.is_file():
                raise ValueError((path, key))
            self.samples.append(dict(question_id=str(key), question=question, answer=answer,
                                     group=group, image_path=path, filename=filename))
        if len(self.samples) != expected:
            raise ValueError((self.manifest, len(self.samples), expected))

    @staticmethod
    def load_image(row):
        from PIL import Image
        with Image.open(row["image_path"]) as image:
            image.thumbnail((640, 640), Image.Resampling.LANCZOS)
            return image.convert("RGB")


def score(dataset, records, predictions):
    groups = {}
    for row, pred in zip(records, predictions, strict=True):
        if pred["question_id"] != row["question_id"] or pred["status"] != "ok":
            raise ValueError(row["question_id"])
        hit = normalize(pred["answer"], dataset) == normalize(row["answer"], dataset)
        pred.update(reference=row["answer"], group=row["group"], filename=row["filename"], correct=hit)
        names = ["overall", row["group"]]
        if dataset == "endovis" and row["group"] != "organ":
            names.append("non_organ")
        for name in names:
            stats = groups.setdefault(name, dict(correct=0, count=0))
            stats["correct"] += int(hit)
            stats["count"] += 1
    for stats in groups.values():
        stats["accuracy"] = 100 * stats["correct"] / stats["count"]
    return groups


def main():
    from pathvqa.pathvqa_official_eval import run_inference, load_pathvqa_model_interface
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=COUNTS, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    store = CrossStore(args.data_root, args.dataset, "validation")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    backend = "visual-selection-prefix" if args.checkpoint else "base"
    model = load_pathvqa_model_interface(backend, args.base_model, args.checkpoint)
    predictions = run_inference(store, store.samples, model, args.output_dir,
                                max_new_tokens=32, temperature=0.0, instruction="",
                                answer_mode="raw", resume=False, overwrite=False, continue_on_error=False)
    groups = score(args.dataset, store.samples, predictions)
    summary = dict(dataset=args.dataset, backend=backend, checkpoint=args.checkpoint,
                   base_model=args.base_model, split="validation", instruction=None, max_edge=640,
                   max_new_tokens=32, temperature=0, groups=groups,
                   overall_accuracy=groups["overall"]["accuracy"], count=len(predictions))
    for name, value in (("predictions", predictions), ("summary", summary)):
        (args.output_dir / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2),
                                                       encoding="utf-8")
    print("[VALIDATED]", summary)


if __name__ == "__main__":
    main()
