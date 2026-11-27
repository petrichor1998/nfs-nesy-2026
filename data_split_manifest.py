import json
import os

from torch.utils.data import DataLoader, Subset


DATA_SPLIT_FILENAME = "data_split.json"


def _as_int_list(values):
    return [int(value) for value in values]


def _flatten_dataset_indices(dataset):
    indices = list(range(len(dataset)))
    current = dataset

    while hasattr(current, "dataset") and hasattr(current, "indices"):
        parent_indices = _as_int_list(current.indices)
        indices = [parent_indices[index] for index in indices]
        current = current.dataset

    return current, indices


def _root_dataset(dataset):
    current = dataset
    while hasattr(current, "dataset") and hasattr(current, "indices"):
        current = current.dataset
    return current


def _split_record(loader, split_name, shuffle):
    root, indices = _flatten_dataset_indices(loader.dataset)
    return {
        "split": split_name,
        "dataset_type": f"{type(root).__module__}.{type(root).__name__}",
        "root_length": len(root),
        "count": len(indices),
        "indices": indices,
        "batch_size": loader.batch_size,
        "shuffle": bool(shuffle),
        "num_workers": int(getattr(loader, "num_workers", 0)),
        "pin_memory": bool(getattr(loader, "pin_memory", False)),
    }


def build_data_split_manifest(train_loader, val_loader, test_loader):
    return {
        "version": 1,
        "splits": {
            "train": _split_record(train_loader, "train", shuffle=True),
            "val": _split_record(val_loader, "val", shuffle=False),
            "test": _split_record(test_loader, "test", shuffle=False),
        },
    }


def save_data_split_manifest(run_dir, train_loader, val_loader, test_loader):
    manifest = build_data_split_manifest(train_loader, val_loader, test_loader)
    path = os.path.join(run_dir, DATA_SPLIT_FILENAME)
    with open(path, "w") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return {
        "path": path,
        "version": manifest["version"],
        "split_counts": {
            split_name: split_record["count"]
            for split_name, split_record in manifest["splits"].items()
        },
    }


def load_data_split_manifest(run_dir):
    path = os.path.join(run_dir, DATA_SPLIT_FILENAME)
    if not os.path.exists(path):
        return None
    with open(path, "r") as handle:
        return json.load(handle)


def _loader_from_split(loader, split_record):
    root = _root_dataset(loader.dataset)
    dataset_type = f"{type(root).__module__}.{type(root).__name__}"
    if dataset_type != split_record["dataset_type"]:
        raise ValueError(
            f"{split_record['split']} root dataset type mismatch: "
            f"manifest={split_record['dataset_type']} current={dataset_type}"
        )
    if len(root) != split_record["root_length"]:
        raise ValueError(
            f"{split_record['split']} root dataset length mismatch: "
            f"manifest={split_record['root_length']} current={len(root)}"
        )

    dataset = Subset(root, _as_int_list(split_record["indices"]))
    num_workers = int(getattr(loader, "num_workers", split_record.get("num_workers", 0)))
    loader_kwargs = {
        "batch_size": loader.batch_size,
        "shuffle": bool(split_record["shuffle"]),
        "num_workers": num_workers,
        "pin_memory": bool(getattr(loader, "pin_memory", split_record.get("pin_memory", False))),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
    return DataLoader(dataset, **loader_kwargs)


def apply_data_split_manifest(train_loader, val_loader, test_loader, manifest):
    if manifest.get("version") != 1:
        raise ValueError(f"Unsupported data split manifest version: {manifest.get('version')}")

    splits = manifest["splits"]
    return (
        _loader_from_split(train_loader, splits["train"]),
        _loader_from_split(val_loader, splits["val"]),
        _loader_from_split(test_loader, splits["test"]),
    )
