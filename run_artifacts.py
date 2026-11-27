"""Load saved companion checkpoints, data splits, and preprocessing."""

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

from data_split_manifest import apply_data_split_manifest, load_data_split_manifest
from train import build_model, get_class_names, get_dataset_loaders, set_seed


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def uses_normalization(dataset_name):
    return dataset_name not in ("custom", "GT43")


def image_transform(dataset_name, preprocessing=None):
    if preprocessing:
        transforms = []
        for step in preprocessing:
            operation = step["operation"]
            if operation == "resize":
                transforms.append(T.Resize(
                    step["size"], interpolation=T.InterpolationMode[step["interpolation"]],
                    max_size=step["max_size"], antialias=step["antialias"],
                ))
            elif operation == "tensor":
                transforms.append(T.ToTensor())
            elif operation == "normalize":
                transforms.append(T.Normalize(step["mean"], step["std"]))
        return T.Compose(transforms)
    if dataset_name == "GT43":
        return T.Compose([T.ToTensor(), T.Resize((224, 224))])
    transforms = [T.Resize((224, 224)), T.ToTensor()]
    if uses_normalization(dataset_name):
        transforms.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(transforms)


def display_image(tensor, dataset_name, preprocessing=None):
    image = tensor.detach().cpu()
    normalization = None
    if preprocessing:
        normalization = next((step for step in preprocessing if step["operation"] == "normalize"), None)
    elif uses_normalization(dataset_name):
        normalization = {"mean": IMAGENET_MEAN, "std": IMAGENET_STD}
    if normalization is not None:
        means = image.new_tensor(normalization["mean"])[:, None, None]
        scales = image.new_tensor(normalization["std"])[:, None, None]
        image = image * scales + means
    return T.ToPILImage()(image.clamp(0, 1))


class SavedRun:
    def __init__(self, run_dir):
        self.path = Path(run_dir).resolve()
        if not (self.path / "metrics.json").is_file():
            raise ValueError(f"Training metrics are missing from {self.path}. Complete training first.")
        self.manifest = read_json(self.path / "config.json")
        self.dataset_name = self.manifest["dataset_name"]
        self.params = self.manifest["params"]
        self.rules_dir = self.path / "rule_extraction"
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.class_names = self.manifest.get("class_names")
        self.preprocessing = self.manifest.get("inference_preprocessing")
        self.loaders = None

    def transform(self):
        return image_transform(self.dataset_name, self.preprocessing)

    def display(self, tensor):
        return display_image(tensor, self.dataset_name, self.preprocessing)

    def data(self):
        if self.loaders is None:
            splits = load_data_split_manifest(self.path)
            if splits is None:
                raise ValueError("Missing training data_split.json.")
            training_args = argparse.Namespace(**self.manifest["cli_args"])
            set_seed(self.manifest["seed"])
            train, val, test, num_classes, _ = get_dataset_loaders(
                self.dataset_name, self.params["batch_size"], training_args,
            )
            if self.class_names is None:
                self.class_names = get_class_names(train.dataset, num_classes)
            loaders = apply_data_split_manifest(train, val, test, splits)
            self.loaders = tuple(
                DataLoader(
                    loader.dataset, batch_size=loader.batch_size, shuffle=False,
                    num_workers=training_args.num_workers, pin_memory=self.device.type == "cuda",
                    persistent_workers=training_args.num_workers > 0,
                )
                for loader in loaders
            )
        return self.loaders

    def checkpoint_role(self, checkpoint=None):
        rule_metrics = self.rules_dir / "metrics.json"
        if checkpoint is None and rule_metrics.is_file():
            checkpoint = read_json(rule_metrics).get("checkpoint_role")
        checkpoint = checkpoint or "best"
        if checkpoint not in ("best", "latest"):
            raise ValueError(f"Unknown checkpoint role {checkpoint!r}.")
        return checkpoint

    def model(self, checkpoint=None):
        role = self.checkpoint_role(checkpoint)
        if self.class_names is None:
            self.data()
        model, num_filters = build_model(
            self.manifest["model_name"], len(self.class_names), pretrained=False,
        )
        weights = torch.load(
            self.path / "checkpoints" / f"{role}.pt", map_location="cpu", weights_only=True,
        )
        model.load_state_dict(weights["model_state_dict"])
        return model.to(self.device).eval(), num_filters, weights
