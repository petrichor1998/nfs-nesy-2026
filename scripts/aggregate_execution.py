#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path


TRAIN_METADATA_KEYS = {
    "dataset_label",
    "experiment_id",
    "model_name",
    "run",
    "seed",
    "execution",
    "params",
    "data_split",
    "legacy_artifacts",
    "checkpoints_dir",
    "best_checkpoint",
    "latest_checkpoint",
    "checkpoint_policy",
    "best_epoch",
    "best_val_accuracy",
    "selected_checkpoint",
    "effective_dataset_defaults",
}

RULE_METADATA_KEYS = {
    "dataset_label",
    "experiment_id",
    "model_name",
    "run",
    "seed",
    "execution",
    "rule_file",
    "checkpoint_path",
    "foldsem_params",
    "filter_binarization",
    "threshold_params",
    "rule_extraction_label",
    "rule_extraction_dir",
}

METRIC_DECIMAL_PLACES = 5
RULE_EXTRACTION_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

PROVENANCE_CONTAINER_KEYS = {
    "effective_dataset_defaults",
    "execution",
    "filter_binarization",
    "foldsem_params",
    "legacy_artifacts",
    "metadata",
    "params",
    "threshold_params",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate training and rule-extraction metrics for one execution folder.",
    )
    parser.add_argument(
        "path",
        help="Path to an execution folder, or to a run directory inside that execution folder.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON path. Defaults to <execution_dir>/execution_summary.json",
    )
    parser.add_argument(
        "--rule-extraction-label",
        default=None,
        help=(
            "Aggregate a labeled rule-extraction variant from "
            "rule_extraction_variants/<label>/metrics.json instead of rule_extraction/metrics.json."
        ),
    )
    return parser.parse_args()


def load_json(path: Path):
    with path.open("r") as handle:
        return json.load(handle)


def is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def round_float_metrics(value, parent_key=None):
    if parent_key in PROVENANCE_CONTAINER_KEYS:
        return value
    if isinstance(value, dict):
        return {key: round_float_metrics(child, key) for key, child in value.items()}
    if isinstance(value, list):
        return [round_float_metrics(child, parent_key) for child in value]
    if isinstance(value, float) and math.isfinite(value):
        return round(value, METRIC_DECIMAL_PLACES)
    return value


def validate_rule_extraction_label(label):
    if label is None or label == "":
        return None
    if not RULE_EXTRACTION_LABEL_RE.match(label):
        raise ValueError(
            "rule extraction labels must start with an alphanumeric character and "
            "contain only letters, numbers, dots, underscores, or hyphens."
        )
    if label in {".", ".."}:
        raise ValueError("rule extraction labels cannot be '.' or '..'.")
    return label


def rule_metrics_path_for(run_dir: Path, label=None):
    if label:
        return run_dir / "rule_extraction_variants" / label / "metrics.json"
    return run_dir / "rule_extraction" / "metrics.json"


def flatten_numeric_metrics(payload, prefix="", skip_keys=None):
    skip_keys = skip_keys or set()
    flat = {}
    for key, value in payload.items():
        if key in skip_keys:
            continue
        metric_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten_numeric_metrics(value, metric_key, skip_keys=set()))
        elif is_finite_number(value):
            flat[metric_key] = float(value)
    return flat


def summarize_values(values):
    if not values:
        return None
    if len(values) == 1:
        std = 0.0
    else:
        std = float(statistics.stdev(values))
    return {
        "count": len(values),
        "mean": float(statistics.mean(values)),
        "std": std,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def find_execution_dir(input_path: Path):
    path = input_path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    if (path / "config.json").exists():
        return None, path
    run_dirs = sorted(child for child in path.iterdir() if child.is_dir() and (child / "config.json").exists())
    if not run_dirs:
        raise FileNotFoundError(
            "Could not find any run directories with config.json under "
            f"{path}. Pass an execution directory or a run directory inside it."
        )
    return path, None


def build_run_record(run_dir: Path, rule_extraction_label=None):
    config_path = run_dir / "config.json"
    training_metrics_path = run_dir / "metrics.json"
    rule_metrics_path = rule_metrics_path_for(run_dir, rule_extraction_label)

    config = load_json(config_path)
    training_metrics = load_json(training_metrics_path) if training_metrics_path.exists() else None
    rule_metrics = load_json(rule_metrics_path) if rule_metrics_path.exists() else None

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "run": config.get("run"),
        "seed": config.get("seed"),
        "config_path": str(config_path),
        "training_metrics_path": str(training_metrics_path) if training_metrics_path.exists() else None,
        "rule_metrics_path": str(rule_metrics_path) if rule_metrics_path.exists() else None,
        "training_metrics": training_metrics,
        "rule_extraction_metrics": rule_metrics,
    }


def aggregate_section(run_records, key, skip_keys):
    collected = {}
    for record in run_records:
        payload = record.get(key)
        if not isinstance(payload, dict):
            continue
        flat_metrics = flatten_numeric_metrics(payload, skip_keys=skip_keys)
        for metric_name, metric_value in flat_metrics.items():
            collected.setdefault(metric_name, []).append(metric_value)

    aggregated = {}
    for metric_name in sorted(collected):
        summary = summarize_values(collected[metric_name])
        if summary is not None:
            aggregated[metric_name] = summary
    return aggregated


def build_table_summary(metadata, run_records, aggregated_training, aggregated_rule):
    summary = {
        "execution_id": metadata.get("execution_id"),
        "launch_timestamp": metadata.get("launch_timestamp"),
        "experiment_id": metadata.get("experiment_id"),
        "experiment_display_name": metadata.get("experiment_display_name"),
        "dataset_label": metadata.get("dataset_label"),
        "model_name": metadata.get("model_name"),
        "seed": metadata.get("seed"),
        "runs_requested": metadata.get("runs_requested"),
        "runs_discovered": len(run_records),
        "runs_with_training_metrics": sum(1 for record in run_records if record.get("training_metrics") is not None),
        "runs_with_rule_metrics": sum(1 for record in run_records if record.get("rule_extraction_metrics") is not None),
    }

    for metric_name, stats in aggregated_training.items():
        summary[f"train.{metric_name}.mean"] = stats["mean"]
        summary[f"train.{metric_name}.std"] = stats["std"]
        summary[f"train.{metric_name}.count"] = stats["count"]

    for metric_name, stats in aggregated_rule.items():
        summary[f"rule.{metric_name}.mean"] = stats["mean"]
        summary[f"rule.{metric_name}.std"] = stats["std"]
        summary[f"rule.{metric_name}.count"] = stats["count"]

    return summary


def collect_consistency_checks(run_records):
    tracked_keys = ["experiment_id", "dataset_label", "model_name"]
    checks = {}
    for key in tracked_keys:
        values = sorted(
            {
                record.get("training_metrics", {}).get(key)
                for record in run_records
                if isinstance(record.get("training_metrics"), dict) and record.get("training_metrics", {}).get(key) is not None
            }
        )
        checks[key] = {
            "values": values,
            "consistent": len(values) <= 1,
        }

    split_hashes = []
    for record in run_records:
        metrics = record.get("training_metrics")
        if not isinstance(metrics, dict):
            continue
        split_path = metrics.get("data_split", {}).get("path")
        if not split_path:
            continue
        path = Path(split_path)
        if not path.exists():
            continue
        split_payload = load_json(path).get("splits")
        if split_payload is None:
            continue
        normalized = json.dumps(
            split_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        split_hashes.append(hashlib.sha256(normalized).hexdigest())
    checks["data_split"] = {
        "values": sorted(set(split_hashes)),
        "consistent": bool(split_hashes) and len(set(split_hashes)) == 1,
        "runs_checked": len(split_hashes),
    }
    checks["seed"] = {
        "values": sorted(
            {
                record.get("training_metrics", {}).get("seed")
                for record in run_records
                if isinstance(record.get("training_metrics"), dict)
                and record.get("training_metrics", {}).get("seed") is not None
            }
        ),
        "consistent": True,
        "policy": "run seeds may differ; data-split identity is checked separately",
    }
    return checks


def main():
    args = parse_args()
    rule_extraction_label = validate_rule_extraction_label(args.rule_extraction_label)
    execution_dir, single_run_dir = find_execution_dir(Path(args.path))

    if single_run_dir is not None:
        run_dirs = [single_run_dir]
    else:
        run_dirs = sorted(child for child in execution_dir.iterdir() if child.is_dir() and (child / "config.json").exists())

    run_records = [build_run_record(run_dir, rule_extraction_label) for run_dir in run_dirs]
    if not run_records:
        raise RuntimeError(f"No run records found under {execution_dir}")

    manifest = load_json(Path(run_records[0]["config_path"]))
    execution = manifest.get("execution", {})
    if execution_dir is None:
        if execution.get("execution_id") and single_run_dir.parent.name == execution.get("execution_id"):
            execution_dir = single_run_dir.parent
        else:
            execution_dir = single_run_dir
    experiment = manifest.get("experiment", {})
    metadata = {
        "execution_dir": str(execution_dir),
        "execution_id": execution.get("execution_id", execution_dir.name),
        "launch_timestamp": execution.get("launch_timestamp"),
        "experiment_id": experiment.get("id", manifest.get("experiment_id")),
        "experiment_display_name": experiment.get("display_name"),
        "dataset_label": manifest.get("dataset_label"),
        "model_name": manifest.get("model_name"),
        "seed": manifest.get("seed"),
        "runs_requested": manifest.get("cli_args", {}).get("runs"),
        "rule_extraction_label": rule_extraction_label,
    }

    aggregated_training = aggregate_section(run_records, "training_metrics", TRAIN_METADATA_KEYS)
    aggregated_rule = aggregate_section(run_records, "rule_extraction_metrics", RULE_METADATA_KEYS)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "status": {
            "runs_discovered": len(run_records),
            "runs_with_training_metrics": sum(1 for record in run_records if record.get("training_metrics") is not None),
            "runs_with_rule_metrics": sum(1 for record in run_records if record.get("rule_extraction_metrics") is not None),
            "missing_training_metrics": [record["run_name"] for record in run_records if record.get("training_metrics") is None],
            "missing_rule_metrics": [record["run_name"] for record in run_records if record.get("rule_extraction_metrics") is None],
            "consistency_checks": collect_consistency_checks(run_records),
        },
        "aggregates": {
            "training": aggregated_training,
            "rule_extraction": aggregated_rule,
        },
        "paper_summary": build_table_summary(metadata, run_records, aggregated_training, aggregated_rule),
        "runs": run_records,
    }
    summary = round_float_metrics(summary)

    if args.output:
        output_path = Path(args.output).expanduser().resolve()
    elif rule_extraction_label:
        output_path = execution_dir / f"execution_summary_{rule_extraction_label}.json"
    else:
        output_path = execution_dir / "execution_summary.json"
    with output_path.open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    print(f"[done] execution summary saved to {output_path}")


if __name__ == "__main__":
    main()
