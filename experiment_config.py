import json
import os
import re
import secrets
from copy import deepcopy
from datetime import datetime


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIGS_DIR = os.path.join(SCRIPT_DIR, "configs", "experiments")
DATASET_DEFAULTS_PATH = os.path.join(SCRIPT_DIR, "configs", "dataset_defaults.json")
DATASET_DEFAULT_ALIASES = {
    "exp1": "nfs_ab1",
    "exp3": "nfs",
    "exp4": "nfs_ab2",
    "exp5": "nfs_ab3",
    "exp7": "nfe",
}
PAPER_METHODS = ["nf", "nfe", "nfs", "nfs_ab1", "nfs_ab2", "nfs_ab3"]
PAPER_SIGMOID_THRESHOLD = 0.5
PAPER_FOLDSEM_DEFAULTS = {
    "P2": {"ratio": 0.8, "tail": 0.005},
    "P3.1": {"ratio": 0.8, "tail": 0.005},
    "P3.2": {"ratio": 0.8, "tail": 0.005},
    "P3.3": {"ratio": 0.8, "tail": 0.005},
    "P5": {"ratio": 10, "tail": 0.0001},
    "P10": {"ratio": 10, "tail": 0.0001},
    "GT43": {"ratio": 10, "tail": 0.0001},
    "DTD": {"ratio": 10, "tail": 0.0001},
    "oxfordpets": {"ratio": 10, "tail": 0.0001},
    "Flowers": {"ratio": 10, "tail": 0.0001},
}
PAPER_METHOD_FOLDSEM_OVERRIDES = {
    "nfs": {
        dataset: {"ratio": 0.8, "tail": 0.005}
        for dataset in PAPER_FOLDSEM_DEFAULTS
    }
}


def get_expected_foldsem_defaults(dataset: str, method: str) -> dict:
    return deepcopy(
        PAPER_METHOD_FOLDSEM_OVERRIDES.get(method, {}).get(
            dataset,
            PAPER_FOLDSEM_DEFAULTS[dataset],
        )
    )


def repo_path(*parts: str) -> str:
    return os.path.join(SCRIPT_DIR, *parts)


def save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_experiment_config(config_path: str | None = None, experiment: str | None = None, legacy_exp_num: int | None = None):
    if config_path:
        resolved_path = os.path.abspath(os.path.expanduser(config_path))
    else:
        if experiment is None:
            experiment = f"exp{legacy_exp_num}"
        resolved_path = os.path.join(CONFIGS_DIR, f"{experiment}.json")

    with open(resolved_path, "r") as handle:
        config = json.load(handle)

    config = deepcopy(config)
    config["config_path"] = resolved_path
    return config


def load_dataset_defaults():
    with open(DATASET_DEFAULTS_PATH, "r") as handle:
        payload = json.load(handle)
    return deepcopy(payload)


def deep_merge_dict(base: dict, override: dict) -> dict:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def get_dataset_defaults(dataset_label: str, experiment_id: str | None = None) -> dict:
    payload = load_dataset_defaults()
    defaults = deepcopy(payload.get("default", {}))
    if experiment_id:
        experiment_id = DATASET_DEFAULT_ALIASES.get(experiment_id, experiment_id)
        defaults = deep_merge_dict(
            defaults,
            deepcopy(payload.get("dataset_methods", {}).get(dataset_label, {}).get(experiment_id, {})),
        )
    return defaults


def get_run_rule_defaults(
    dataset_label: str,
    experiment_id: str,
    saved_defaults: dict | None = None,
) -> dict:
    """Keep training provenance, but refresh current rule-extraction defaults."""
    current_defaults = get_dataset_defaults(dataset_label, experiment_id)
    resolved = deepcopy(saved_defaults) if saved_defaults is not None else deepcopy(current_defaults)

    current_sigmoid_threshold = (
        current_defaults.get("threshold", {}).get("sigmoid_threshold")
    )
    if current_sigmoid_threshold is not None:
        resolved.setdefault("threshold", {})["sigmoid_threshold"] = current_sigmoid_threshold

    current_foldsem = (
        current_defaults.get("rule_extraction", {}).get("foldsem")
    )
    if current_foldsem is not None:
        resolved.setdefault("rule_extraction", {})["foldsem"] = deepcopy(current_foldsem)

    return resolved


def validate_paper_sigmoid_thresholds(payload: dict | None = None) -> list[str]:
    payload = load_dataset_defaults() if payload is None else payload
    errors = []

    default_threshold = payload.get("default", {}).get("threshold", {}).get("sigmoid_threshold")
    if default_threshold != PAPER_SIGMOID_THRESHOLD:
        errors.append(
            f"default: expected {PAPER_SIGMOID_THRESHOLD}, found {default_threshold}"
        )

    dataset_methods = payload.get("dataset_methods", {})
    for dataset in PAPER_FOLDSEM_DEFAULTS:
        for method in PAPER_METHODS:
            actual = (
                dataset_methods.get(dataset, {})
                .get(method, {})
                .get("threshold", {})
                .get("sigmoid_threshold")
            )
            if actual != PAPER_SIGMOID_THRESHOLD:
                errors.append(
                    f"{dataset}/{method}: expected {PAPER_SIGMOID_THRESHOLD}, found {actual}"
                )
    return errors


def validate_paper_foldsem_defaults(payload: dict | None = None) -> list[str]:
    payload = load_dataset_defaults() if payload is None else payload
    dataset_methods = payload.get("dataset_methods", {})
    errors = []
    for dataset in PAPER_FOLDSEM_DEFAULTS:
        for method in PAPER_METHODS:
            expected = get_expected_foldsem_defaults(dataset, method)
            actual = (
                dataset_methods.get(dataset, {})
                .get(method, {})
                .get("rule_extraction", {})
                .get("foldsem")
            )
            if actual != expected:
                errors.append(
                    f"{dataset}/{method}: expected {expected}, found {actual}"
                )
    return errors


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.strip().lower())
    return slug.strip("-") or "run"


def create_execution_metadata(execution_id: str | None = None) -> dict:
    if execution_id is None:
        launch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        execution_id = f"{launch_timestamp}_exec{secrets.token_hex(3)}"
    else:
        execution_id = execution_id.strip()
        if not execution_id:
            raise ValueError("execution_id must not be empty")
        if "_exec" in execution_id:
            launch_timestamp = execution_id.split("_exec", 1)[0]
        else:
            launch_timestamp = None
    return {
        "execution_id": execution_id,
        "launch_timestamp": launch_timestamp,
    }


def build_run_dir(
    experiment_id: str,
    dataset_label: str,
    model_name: str,
    run: int,
    seed: int,
    execution_id: str,
):
    return repo_path(
        "runs",
        slugify(experiment_id),
        slugify(dataset_label),
        slugify(model_name),
        execution_id,
        f"run{run}_seed{seed}",
    )
