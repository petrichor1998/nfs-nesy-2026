"""Label rule predicates using overlaps between filter activations and concept masks."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from run_artifacts import SavedRun, read_json
from train import PLACES_CLASS_LISTS
from visualize_filters import learned_filters, rank_activations, resized_map, validate_filters


@dataclass
class AnnotatedImage:
    path: Path
    masks: tuple
    ade20k: bool = False


class AnnotationDataset(Dataset):
    def __init__(self, records, transform):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        with Image.open(self.records[index].path) as image:
            return self.transform(image.convert("RGB")), index


def manifest_records(manifest):
    return [
        AnnotatedImage(
            manifest.parent / row["image"],
            tuple((mask["concept"], manifest.parent / mask["path"]) for mask in row["masks"]),
        )
        for row in read_json(manifest)
    ]


def ade20k_records(root, classes):
    training = root / "images" / "ADE" / "training"
    if not training.is_dir():
        raise ValueError(f"Expected ADE20K training annotations in {training}.")
    for path in sorted(training.rglob("ADE_train_*.json")):
        if classes and path.parent.name not in classes:
            continue
        with path.open(encoding="latin1") as file:
            annotation = json.load(file)["annotation"]
        masks = tuple(
            (item["raw_name"], path.parent / item["instance_mask"])
            for item in annotation["object"] if item.get("instance_mask") and item.get("raw_name")
        )
        if masks:
            yield AnnotatedImage(path.parent / annotation["filename"], masks, ade20k=True)


def mask_unions(record, size):
    unions = {}
    with Image.open(record.path) as image:
        original_size = image.size
    for concept, path in record.masks:
        concept = concept.strip()
        if not concept:
            raise ValueError(f"Missing concept name for {path}.")
        with Image.open(path) as mask:
            if mask.size != original_size:
                raise ValueError(f"Mask {path} dimensions do not match {record.path}.")
            # ADE20K marks the primary visible instance in white.
            pixels = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST))
        visible = pixels == 255 if record.ade20k else pixels > 0
        if concept in unions:
            unions[concept] |= visible
        else:
            unions[concept] = visible
    return unions


def score_concepts(records, activations):
    totals = defaultdict(float)
    for activation in activations:
        height, width = activation.image.shape[-2:]
        feature_map = resized_map(activation.feature_map, (height, width))
        cutoff = torch.quantile(feature_map.flatten(), 0.5)
        region = ((feature_map >= cutoff) & (feature_map > 0)).numpy()
        if not region.any():
            continue
        for concept, mask in mask_unions(records[activation.index], (width, height)).items():
            overlap = np.count_nonzero(region & mask)
            if overlap:
                totals[concept] += overlap / np.count_nonzero(region | mask)
    return sorted(
        ((concept, total / len(activations)) for concept, total in totals.items()),
        key=lambda item: (-item[1], item[0]),
    )


def predicate_label(filter_id, concepts):
    if not concepts:
        return None
    names = [
        re.sub(r"[^a-z0-9]+", "_", concept.lower()).strip("_") or "concept"
        for concept in concepts
    ]
    return f"filter_{filter_id}_" + "_".join(names)


def label_rules(rules, mapping):
    predicate = re.compile(r"(?<![\w])\d+(?=\(\s*X\b)")
    labeled = []
    for line in rules.splitlines():
        head, separator, body = line.partition(":-")
        if separator:
            body = predicate.sub(lambda match: mapping.get(int(match[0])) or match[0], body)
        labeled.append(head + separator + body)
    return "\n".join(labeled) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    annotations = parser.add_mutually_exclusive_group(required=True)
    annotations.add_argument("--ade20k", type=Path, metavar="ROOT")
    annotations.add_argument("--masks", type=Path, metavar="MANIFEST_JSON")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--limit-images", type=int, help="Limit the annotation pool for a smoke test")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.top_k < 1 or not 0 <= args.margin <= 1:
        parser.error("--top-k must be positive and --margin must be in [0, 1].")
    if args.limit_images is not None and args.limit_images < 1:
        parser.error("--limit-images must be positive.")

    try:
        saved = SavedRun(args.run_dir)
        output = args.output or saved.path / "semantic_labels"
        if output.exists():
            raise ValueError(f"{output} already exists. Choose a new --output directory.")
        rules = (saved.rules_dir / "rules.txt").read_text(encoding="utf-8")
        model, num_filters, _ = saved.model()
        filters = validate_filters(learned_filters(rules, num_filters), num_filters)
        if args.ade20k:
            annotations = ade20k_records(args.ade20k, PLACES_CLASS_LISTS.get(saved.dataset_name))
            records = list(islice(annotations, args.limit_images))
        else:
            records = manifest_records(args.masks)[:args.limit_images]
        if not records:
            raise ValueError("No annotated images matched the selected dataset.")
        dataset = AnnotationDataset(records, saved.transform())
        loader = DataLoader(dataset, batch_size=saved.params["batch_size"], shuffle=False)
        ranked = rank_activations(model, loader, filters, args.top_k, saved.device)
        evidence = {}
        mapping = {}
        for filter_id, activations in ranked.items():
            scores = score_concepts(records, activations)
            selected = [concept for concept, score in scores if score >= scores[0][1] - args.margin]
            mapping[filter_id] = predicate_label(filter_id, selected)
            evidence[filter_id] = {
                "label": mapping[filter_id], "concepts": selected,
                "mean_iou": dict(scores),
                "images": [str(records[activation.index].path) for activation in activations],
            }
        output.mkdir(parents=True)
        (output / "filter_concepts.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        (output / "rules_labeled.txt").write_text(label_rules(rules, mapping), encoding="utf-8")
        print(output.resolve())
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
