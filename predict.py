"""Predict a class for one image and render its filter heatmaps."""

import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from foldsem_api import FoldsemClient, FoldsemError
from run_artifacts import SavedRun, read_json
from visualize_filters import Activation, learned_filters, validate_filters, write_gallery


def binary_features(features, config):
    norms = torch.linalg.norm(features.cpu(), ord=2, dim=(-2, -1))
    threshold = config["threshold"]
    if threshold is not None:
        shift = norms.new_tensor(threshold)
        if shift.shape != norms.shape or not shift.isfinite().all():
            raise ValueError("The saved rule thresholds do not match the checkpoint.")
        if config["method"] == "ebp":
            return (norms >= shift).int().tolist()
        norms = norms - shift
    return (torch.sigmoid(norms) > config["sigmoid_cutoff"]).int().tolist()


def rule_class(prediction, class_names):
    if prediction is None:
        return None
    if isinstance(prediction, bool) or not isinstance(prediction, (str, int, float)):
        raise FoldsemError("FOLD-SE-M returned an unexpected prediction format.")
    label = str(prediction)
    if label.isdecimal() and int(label) < len(class_names):
        return class_names[int(label)]
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--filters", nargs="+", type=int, metavar="ID")
    parser.add_argument("--cnn-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    try:
        saved = SavedRun(args.run_dir)
        output = args.output or saved.path / f"prediction_{args.image.stem}"
        if output.exists():
            raise ValueError(f"{output} already exists. Choose a new --output directory.")
        model, num_filters, _ = saved.model()
        with Image.open(args.image) as image:
            tensor = saved.transform()(image.convert("RGB"))
        with torch.inference_mode():
            logits, features = model(tensor.unsqueeze(0).to(saved.device))
        features = features[0].cpu()
        scores = features.flatten(1).norm(dim=1)
        cnn_id = int(logits.argmax(dim=1).item())
        predictions = {"image": str(args.image), "cnn_class_id": cnn_id, "cnn_class": saved.class_names[cnn_id]}

        rules_path = saved.rules_dir / "rules.txt"
        rule_ids = learned_filters(rules_path.read_text(encoding="utf-8"), num_filters) if rules_path.is_file() else []
        binary = None
        if not args.cnn_only:
            metrics_path = saved.rules_dir / "metrics.json"
            if not metrics_path.is_file():
                raise ValueError("Generate rules before requesting a rule prediction, or use --cnn-only.")
            config = read_json(metrics_path).get("filter_binarization")
            if config is None:
                raise ValueError("The saved rules predate prediction metadata. Re-extract them or use --cnn-only.")
            binary = binary_features(features, config)
            model_json = (saved.rules_dir / "foldsem_model.json").read_text(encoding="utf-8").strip()
            prediction = FoldsemClient().predict(model_json, binary)
            predictions.update(rule_result=prediction, rule_class=rule_class(prediction, saved.class_names))
        if args.filters:
            filters = validate_filters(args.filters, num_filters)
        else:
            candidates = [index for index in rule_ids if binary is None or binary[index]]
            filters = sorted(candidates or rule_ids or range(num_filters), key=lambda index: (-float(scores[index]), index))[:3]

        gallery = write_gallery(
            output,
            [(f"Filter {index}", index, [Activation(float(scores[index]), 0, tensor, features[index])])
             for index in filters],
            saved.display,
            lambda _: str(args.image),
        )
        (output / "prediction.json").write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(predictions, indent=2))
        print(gallery.resolve())
    except (FoldsemError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
