"""Extract rules from one completed training run using the FOLD-SE-M API."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from data_split_manifest import apply_data_split_manifest, load_data_split_manifest
from foldsem_api import FoldsemClient, FoldsemError
from simplify_rules import simplify_rule
from train import build_model, get_dataset_loaders, rebuild_dataloader, set_seed
from utils.utils import (
    calculate_threshold,
    create_filter_data_ebp,
    create_filter_data_sigmoid,
    extract_rule_filters,
    find_subset,
    save_top_filter_images,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", choices=("best", "latest"), default="best")
    parser.add_argument("--ratio", type=float, help="Override the preset exception ratio")
    parser.add_argument("--tail", type=float, help="Override the preset tail ratio")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--top-filter-images", type=int, default=0, metavar="N")
    args = parser.parse_args()
    if args.top_filter_images < 0:
        parser.error("Use a nonnegative image count.")
    if args.tables_only and args.top_filter_images:
        parser.error("--top-filter-images requires rules.")

    run = args.run_dir.resolve()
    try:
        if not (run / "metrics.json").is_file():
            raise ValueError("The run must have completed training and written metrics.json.")
        client = None if args.tables_only else FoldsemClient()
        extract(run, args, client)
    except (FoldsemError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


def extract(run, args, client):
    manifest = json.loads((run / "config.json").read_text())
    splits = load_data_split_manifest(run)
    if splits is None:
        raise ValueError("Missing training data_split.json.")

    model_name = manifest["model_name"]
    dataset = manifest["dataset_name"]
    method = manifest["experiment"]["trainer_mode"]
    params = manifest["params"]
    threshold_cfg = params["threshold"]
    defaults = manifest["effective_dataset_defaults"]
    foldsem_defaults = defaults["rule_extraction"]["foldsem"]
    ratio = args.ratio if args.ratio is not None else foldsem_defaults["ratio"]
    tail = args.tail if args.tail is not None else foldsem_defaults["tail"]
    if not ratio > 0 or not 0 <= tail <= 1:
        raise ValueError("Use a positive ratio and tail in [0, 1].")
    training_args = argparse.Namespace(**manifest["cli_args"])
    set_seed(manifest["seed"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train, val, test, num_classes, _ = get_dataset_loaders(dataset, params["batch_size"], training_args)
    loaders = apply_data_split_manifest(train, val, test, splits)
    train, val, test = [
        rebuild_dataloader(loader, False, training_args.num_workers, device.type == "cuda")
        for loader in loaders
    ]

    model, num_filters = build_model(model_name, num_classes)
    checkpoint_path = run / "checkpoints" / f"{args.checkpoint}.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    output = run / "rule_extraction"
    output.mkdir(exist_ok=True)
    if (output / "metrics.json").exists():
        raise ValueError(f"Rules already exist in {output}. Move that directory before re-extracting.")
    tables = {split: output / f"{split}_filters.csv" for split in ("train", "val", "test")}
    if method == "ebp":
        create_filter_data_ebp(
            train, val, test, model, *tables.values(), device, num_filters,
            alpha=threshold_cfg["alpha"], gamma=threshold_cfg["gamma"],
        )
        threshold_source = "trained_model"
    else:
        threshold = None
        threshold_source = "none"
        if method == "vanilla":
            threshold = calculate_threshold(
                train, model, device, params, threshold_cfg["alpha"], threshold_cfg["gamma"],
            )
            threshold_source = "trained_model"
        elif threshold_cfg["enabled"]:
            threshold = checkpoint.get("threshold_tensor")
            if not isinstance(threshold, torch.Tensor) or threshold.shape != (num_filters,):
                raise ValueError(f"Expected a saved threshold for {num_filters} filters in {checkpoint_path}.")
            threshold_source = "checkpoint"

        if dataset == "P10" and params["alpha"] != 0:
            indices = find_subset(train, model, device, params, m=0.1, num_classes=num_classes)
            if not indices:
                raise ValueError("P10 confidence selection produced no training rows.")
            train = DataLoader(
                Subset(train.dataset, indices), batch_size=params["batch_size"],
                num_workers=training_args.num_workers, pin_memory=device.type == "cuda",
            )
        create_filter_data_sigmoid(
            train, val, test, model, *tables.values(), device, params, threshold_tensor=threshold,
            sig_threshold=defaults["threshold"]["sigmoid_threshold"],
        )

    if client is None:
        print(f"Saved filter tables to {output}")
        return

    print("Learning and evaluating rules with FOLD-SE-M", flush=True)
    rules, model_json, stats, accuracies = client.learn_and_evaluate(tables, ratio, tail)
    raw_rules = output / "rules_raw.txt"
    raw_rules.write_text(rules + "\n")
    rule_file = output / "rules.txt"
    rule_file.write_text("\n".join(
        simplify_rule(line.replace("str_", "")) for line in rules.splitlines() if line.strip()
    ) + "\n")
    (output / "foldsem_model.json").write_text(model_json + "\n")
    if args.top_filter_images:
        save_top_filter_images(
            model, train.dataset, extract_rule_filters(rule_file, num_filters),
            args.top_filter_images, output / "top_filter_images", device,
        )

    metrics = {
        "experiment_id": manifest["experiment"]["id"],
        "dataset_label": manifest["dataset_label"],
        "model_name": model_name,
        "run": manifest["run"],
        "seed": manifest["seed"],
        "execution": manifest["execution"],
        "rule_accuracy": accuracies,
        "n_rules": stats["n_rules"],
        "n_preds": stats["n_preds"],
        "program_size": stats["size"],
        "foldsem_params": {"ratio": ratio, "tail": tail},
        "threshold_params": threshold_cfg,
        "threshold_source": threshold_source,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_role": args.checkpoint,
        "checkpoint_epoch": checkpoint["epoch"],
        "rule_file": str(rule_file),
    }
    temp_metrics = output / ".metrics.json.tmp"
    temp_metrics.write_text(json.dumps(metrics, indent=2) + "\n")
    temp_metrics.replace(output / "metrics.json")
    print(f"Saved rules and metrics to {output}")


if __name__ == "__main__":
    main()
