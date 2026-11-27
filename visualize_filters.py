"""Export a standalone HTML gallery of the images that most activate each filter."""

import argparse
from dataclasses import dataclass
from heapq import heappush, heapreplace
from html import escape
import json
from pathlib import Path
import re

from matplotlib import colormaps
import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate
from torch.utils.data import Subset

from run_artifacts import SavedRun


PREDICATE = re.compile(r"(?<![\w])(?P<negative>not\s+)?(?P<id>\d+)\(\s*X\b")
RULE_HEAD = re.compile(r"""^\s*(?:target|\d+)\(\s*X\s*,\s*['"]?(\d+)['"]?\s*\)""")


@dataclass
class Activation:
    score: float
    index: int
    image: torch.Tensor
    feature_map: torch.Tensor


def learned_filters(rules, num_filters):
    return sorted({
        int(match["id"])
        for line in rules.splitlines()
        if ":-" in line
        for match in PREDICATE.finditer(line.split(":-", 1)[1])
        if int(match["id"]) < num_filters
    })


def first_class_filters(rules, num_filters):
    entries = {}
    for line in rules.splitlines():
        head, _, body = line.partition(":-")
        match = RULE_HEAD.match(head)
        if match is None:
            continue
        class_id = int(match[1])
        if class_id in entries:
            continue
        entries[class_id] = next((
            int(predicate["id"])
            for predicate in PREDICATE.finditer(body)
            if predicate["negative"] is None and int(predicate["id"]) < num_filters
        ), None)
    return entries


def validate_filters(ids, num_filters):
    filters = sorted(set(ids))
    if not filters:
        raise ValueError("No filter predicates were found. Pass --filters with explicit filter IDs.")
    if filters[0] < 0 or filters[-1] >= num_filters:
        raise ValueError(f"Filter IDs must be in the range 0–{num_filters - 1}.")
    return filters


@torch.inference_mode()
def rank_activations(model, loader, filters, top_k, device):
    heaps = {filter_id: [] for filter_id in filters}
    offset = 0
    for images, _ in loader:
        _, features = model(images.to(device))
        features = features[:, filters].cpu()
        scores = features.flatten(2).norm(dim=2)
        for row, image in enumerate(images):
            index = offset + row
            saved_image = None
            for col, filter_id in enumerate(filters):
                score = float(scores[row, col])
                rank = (score, -index)
                heap = heaps[filter_id]
                if len(heap) == top_k and rank <= heap[0][:2]:
                    continue
                if saved_image is None:
                    saved_image = image.clone()
                activation = Activation(score, index, saved_image, features[row, col].clone())
                candidate = (*rank, activation)
                if len(heap) == top_k:
                    heapreplace(heap, candidate)
                else:
                    heappush(heap, candidate)
        offset += len(images)
    return {
        filter_id: [entry[2] for entry in sorted(heap, reverse=True)]
        for filter_id, heap in heaps.items()
    }


def resized_map(feature_map, size):
    return interpolate(
        feature_map[None, None].float(), size=size, mode="bilinear", align_corners=False,
    )[0, 0]


def sample_identity(dataset, index):
    while isinstance(dataset, Subset):
        index = int(dataset.indices[index])
        dataset = dataset.dataset
    samples = getattr(dataset, "samples", None)
    if samples is not None:
        return str(samples[index][0])
    for name in ("image_paths", "_image_files", "_images"):
        paths = getattr(dataset, name, None)
        if paths is not None:
            return str(paths[index])
    return f"{type(dataset).__name__} index {index}"


def write_gallery(output, groups, display, identify):
    output.mkdir(parents=True)
    records = []
    sections = []
    for number, (title, filter_id, activations) in enumerate(groups):
        tiles = []
        for rank, activation in enumerate(activations, start=1):
            image = display(activation.image).convert("RGB")
            feature_map = resized_map(activation.feature_map, (image.height, image.width)).numpy()
            span = np.ptp(feature_map)
            normalized = (feature_map - feature_map.min()) / span if span else np.zeros_like(feature_map)
            heatmap = Image.fromarray(colormaps["jet"](normalized, bytes=True)[..., :3].copy())
            files = {}
            for label, picture in (
                ("original", image), ("heatmap", heatmap), ("overlay", Image.blend(image, heatmap, 0.5)),
            ):
                filename = f"{number + 1:03d}_{rank:02d}_{label}.png"
                picture.save(output / filename)
                files[label] = filename
            identity = identify(activation.index)
            caption = f"#{rank} · activation {activation.score:.4f} · {identity}"
            images = "".join(
                f'<figure><img src="{filename}" alt="{label}">'
                f"<figcaption>{label.title()}</figcaption></figure>"
                for label, filename in files.items()
            )
            tiles.append(f"<article><p>{escape(caption)}</p><div>{images}</div></article>")
            records.append({
                "group": title, "filter": filter_id, "rank": rank, "sample": identity,
                "score": activation.score, **files,
            })
        if not tiles:
            tiles.append("<p>The first rule has no positive filter predicate.</p>")
        sections.append(f"<section><h2>{escape(title)}</h2>{''.join(tiles)}</section>")

    (output / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Filter heatmaps</title>'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<style>body{font:1rem system-ui;margin:2rem auto;padding:0 1rem;max-width:70rem;color:#152536}'
        'article{margin:1rem 0 2rem} article div{display:flex;flex-wrap:wrap;gap:1rem}'
        'figure{margin:0;flex:0 1 14rem} img{width:100%;height:auto}'
        'p{overflow-wrap:anywhere}figcaption{margin:.35rem 0}</style>'
        f"<main><h1>Filter heatmaps</h1>{''.join(sections)}</main></html>",
        encoding="utf-8",
    )
    (output / "gallery.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return output / "index.html"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", choices=("best", "latest"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--filters", nargs="+", type=int, metavar="ID")
    selection.add_argument("--figure-3", action="store_true")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be positive.")
    if args.figure_3 and args.split != "train":
        parser.error("--figure-3 uses the training split.")

    try:
        saved = SavedRun(args.run_dir)
        output = args.output or saved.path / f"heatmaps_{args.split}"
        if output.exists():
            raise ValueError(f"{output} already exists. Choose a new --output directory.")
        loader = dict(zip(("train", "val", "test"), saved.data()))[args.split]
        model, num_filters, _ = saved.model(args.checkpoint)
        rules = "" if args.filters else (saved.rules_dir / "rules.txt").read_text(encoding="utf-8")
        if args.figure_3:
            entries = first_class_filters(rules, num_filters)
            filters = sorted({value for value in entries.values() if value is not None})
            labels = [
                (class_name, entries.get(index))
                for index, class_name in enumerate(saved.class_names)
            ]
        else:
            filters = validate_filters(args.filters or learned_filters(rules, num_filters), num_filters)
            labels = [(f"Filter {filter_id}", filter_id) for filter_id in filters]
        ranked = rank_activations(
            model, loader, filters, args.top_k or (3 if args.figure_3 else 10), saved.device,
        ) if filters else {}
        groups = [
            (f"{label} · filter {filter_id}" if args.figure_3 and filter_id is not None else label,
             filter_id, ranked.get(filter_id, []))
            for label, filter_id in labels
        ]
        gallery = write_gallery(
            output, groups, saved.display, lambda index: sample_identity(loader.dataset, index),
        )
        print(gallery.resolve())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
