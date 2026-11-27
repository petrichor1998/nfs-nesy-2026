"""Train a paper or custom dataset and optionally extract and aggregate rules."""

import argparse
import subprocess
import sys
from pathlib import Path

from experiment_config import build_run_dir, create_execution_metadata, load_experiment_config
from foldsem_api import FoldsemClient, FoldsemError


METHODS = ("nf", "nfe", "nfs", "nfs_ab1", "nfs_ab2", "nfs_ab3")
MAIN = ("P2", "P3.1", "P3.2", "P3.3", "P5", "P10", "GT43")
APPENDIX = ("DTD", "oxfordpets", "Flowers")
ROOT = Path(__file__).resolve().parent


def run(script, *args):
    subprocess.run([sys.executable, ROOT / script, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=(*MAIN, *APPENDIX, "custom"))
    parser.add_argument("--method", choices=METHODS, default="nfs")
    parser.add_argument("--data-dir", type=Path, help="ImageFolder root for --dataset custom")
    parser.add_argument("--model", choices=("vgg16", "resnet50"), help="Backbone for custom images")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42, help="First training seed")
    parser.add_argument("--k", type=int, help="Class-specific filter count")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()

    custom = args.dataset == "custom"
    if custom != (args.data_dir is not None):
        parser.error("Use --data-dir with --dataset custom.")
    if args.model and not custom:
        parser.error("--model is available for custom datasets. Paper datasets select their own backbone.")
    if args.dataset in APPENDIX and args.method not in ("nfe", "nfs"):
        parser.error("Appendix B reports nfe and nfs.")
    if min(args.epochs, args.batch_size, args.runs) < 1 or args.num_workers < 0:
        parser.error("Use positive epochs, batch size and runs, and a nonnegative worker count.")

    backbone = args.model or ("resnet50" if args.dataset in APPENDIX else "vgg16")
    learning_rate = 5e-6 if backbone == "vgg16" else 1e-4
    beta = 1 if args.dataset in APPENDIX else 5
    k = args.k if args.k is not None else (20 if args.dataset in ("P10", "GT43") else 5)
    if not 1 <= k <= (512 if backbone == "vgg16" else 2048):
        parser.error("--k must be positive and at most the number of backbone filters.")
    if not args.train_only:
        try:
            FoldsemClient()
        except FoldsemError as error:
            parser.error(str(error))

    data_dir = args.data_dir.expanduser().resolve() if custom else None
    if custom and not data_dir.is_dir():
        parser.error(f"Dataset directory does not exist: {data_dir}")
    label = data_dir.name if custom else args.dataset
    execution_id = create_execution_metadata()["execution_id"]
    config = load_experiment_config(experiment=args.method)
    threshold_enabled = str(config["threshold"]["enabled"]).lower()
    train_args = [
        "--datasets", args.dataset, "--experiment", args.method, "--model", backbone,
        "--execution_id", execution_id, "--epochs", args.epochs, "--runs", args.runs,
        "--batch_size", args.batch_size, "--lr", learning_rate, "--beta", beta,
        "--k", k, "--num_workers", args.num_workers, "--seed", args.seed,
        "--threshold_enabled", threshold_enabled, "--increment_run_seed",
    ]
    if custom:
        train_args.extend(["--custom_data_dir", data_dir])

    run_dirs = [
        Path(build_run_dir(args.method, label, backbone, number, args.seed + number - 1, execution_id))
        for number in range(1, args.runs + 1)
    ]
    print(f"Execution directory: {run_dirs[0].parent}", flush=True)
    try:
        run("train.py", *train_args)
        if not args.train_only:
            for run_dir in run_dirs:
                run("generate_results.py", "--run-dir", run_dir)
            run("scripts/aggregate_execution.py", run_dirs[0].parent)
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode or 1, f"{Path(error.cmd[1]).name} failed. See the output above.\n")


if __name__ == "__main__":
    main()
