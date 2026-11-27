import argparse
import contextlib
import io
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms as T

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", os.path.join("/tmp", "matplotlib"))

from torch.utils.tensorboard import SummaryWriter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)


def repo_path(*parts: str) -> str:
    return os.path.join(SCRIPT_DIR, *parts)

from experiment_config import build_run_dir, create_execution_metadata, get_dataset_defaults, load_experiment_config, save_json
from data_split_manifest import save_data_split_manifest

from data_utils.ERIC_datasets import (
    Caltech101_dataloaders,
    Cars196_dataloaders,
    DTD_dataloaders,
    EuroSAT_dataloaders,
    FGVC_Aircraft_dataloaders,
    Flowers102_dataloaders,
    GTSRB_dataloaders,
    ImageFolder_dataloaders,
    MNIST_dataloaders,
    OxfordPets_dataloaders,
    PLACES_dataloaders,
    SUN397_dataloaders,
)
from utils.resnet50 import ResNet50
from utils.utils import (
    GateHeadWithSupCon,
    calculate_sparsity_loss2,
    calculate_sparsity_loss4,
    calculate_threshold,
    checkpoint_metadata,
    compute_probs,
    compute_probs_ebp,
    create_tiny,
    ensure_checkpoint_dir_available,
    evaluate,
    subset_dataloader,
    train,
    train_ebp,
    train_exp2,
    train_supcon,
)
from utils.vgg16 import VGG16

DEFAULT_DATASETS = ["P2", "P3.1", "P3.2", "P3.3", "P5", "P10", "GT43"]
PLACES_CLASS_LISTS = {
    "P2": ["bathroom", "bedroom"],
    "P3.1": ["bathroom", "bedroom", "kitchen"],
    "P3.2": ["desert_road", "forest_road", "street"],
    "P3.3": ["desert_road", "driveway", "highway"],
    "P5": ["bathroom", "bedroom", "kitchen", "dining_room", "living_room"],
    "P10": [
        "bathroom",
        "bedroom",
        "kitchen",
        "dining_room",
        "living_room",
        "home_office",
        "office",
        "waiting_room",
        "conference_room",
        "hotel_room",
    ],
    "dedrf": ["desert_road", "driveway", "forest_road"],
    "dedrs": ["desert_road", "driveway", "street"],
    "defh": ["desert_road", "forest_road", "highway"],
    "dehs": ["desert_road", "highway", "street"],
    "drfh": ["driveway", "forest_road", "highway"],
    "drfs": ["driveway", "forest_road", "street"],
    "drhs": ["driveway", "highway", "street"],
    "fhs": ["forest_road", "highway", "street"],
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def log_line(message: str) -> None:
    print(message, flush=True)


def log_verbose(args, message: str) -> None:
    if args.verbose:
        log_line(message)


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:.1f}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h {int(minutes)}m {rem:.1f}s"


def rebuild_dataloader(loader, shuffle: bool, num_workers: int, pin_memory: bool):
    if num_workers <= 0:
        return loader
    return torch.utils.data.DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True,
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Train the CVPR submission models across supported datasets.",
    )
    parser.add_argument("--model", type=str, default="resnet50", choices=["vgg16", "resnet50"], help="Backbone model to use")
    parser.add_argument("--exp_num", type=int, default=3, choices=range(1, 8), help="Legacy experiment number")
    parser.add_argument("--experiment", type=str, default=None, help="Experiment preset name from configs/experiments, e.g. exp3")
    parser.add_argument("--config", type=str, default=None, help="Path to a custom experiment config JSON file")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, help="List of dataset names to train on")
    parser.add_argument("--tiny", action="store_true", help="Use deterministic small subsets for smoke tests across train/val/test")
    parser.add_argument("--tiny_enabled", choices=["true", "false", "1", "0", "yes", "no"], default=None, help="Override dataset-default tiny mode on or off")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--runs", type=int, default=5, help="Number of runs per dataset")
    parser.add_argument("--run_start", type=int, default=1, help="First run number to write; useful for appending runs to an existing execution")
    parser.add_argument("--increment_run_seed", action="store_true", help="Use seed + run - 1 for each run instead of carrying one RNG stream across runs")
    parser.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--l2", type=float, default=5e-3, help="Weight decay")
    parser.add_argument("--alpha", type=float, default=1.0, help="Classification loss weight")
    parser.add_argument("--beta", type=float, default=5.0, help="Sparsity loss weight")
    parser.add_argument("--beta_supcon", type=float, default=1.0, help="SupCon weight for experiment 6")
    parser.add_argument("--gamma_sparsity", type=float, default=10.0, help="Sparsity weight for experiment 6")
    parser.add_argument("--delta_entropy", type=float, default=1.0, help="Entropy weight for experiment 6")
    parser.add_argument("--patience", type=int, default=10, help="LR scheduler patience")
    parser.add_argument("--decay_factor", type=float, default=0.5, help="LR scheduler decay factor")
    parser.add_argument("--lambda_ebp", type=float, default=1e-3, help="Elite BackProp loss weight")
    parser.add_argument("--k", type=int, default=None, help="Override the dataset/config elite-filter count")
    parser.add_argument("--threshold_enabled", choices=["true", "false", "1", "0", "yes", "no"], default=None, help="Override whether activation-threshold subtraction is enabled")
    parser.add_argument("--threshold_alpha", type=float, default=None, help="Override activation-threshold mean coefficient")
    parser.add_argument("--threshold_gamma", type=float, default=None, help="Override activation-threshold std coefficient")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--execution_id", type=str, default=None, help="Optional shared execution id for grouping all runs from one launch")
    parser.add_argument("--custom_data_dir", type=str, default=None, help="Path to a custom ImageFolder-style dataset")
    parser.add_argument("--custom_val_split", type=float, default=0.1, help="Validation split for a custom dataset without explicit val/")
    parser.add_argument("--custom_test_split", type=float, default=0.1, help="Test split for a custom dataset without explicit test/")
    parser.add_argument("--custom_split_seed", type=int, default=42, help="Seed for deterministic custom dataset splits")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker count for training/evaluation")
    parser.add_argument("--log_every", type=int, default=0, help="Print batch progress every N training batches; 0 disables batch logs")
    parser.add_argument("--verbose", action="store_true", help="Print detailed dataset, artifact, and batch-level progress details")
    parser.add_argument("--no_progress", action="store_true", help="Disable tqdm progress bars for cleaner log files")
    parser.add_argument("--tiny_train_samples", type=int, default=256, help="Number of training samples to keep when --tiny is enabled")
    parser.add_argument("--tiny_val_samples", type=int, default=128, help="Number of validation samples to keep when --tiny is enabled")
    parser.add_argument("--tiny_test_samples", type=int, default=128, help="Number of test samples to keep when --tiny is enabled")
    parser.add_argument("--tiny_seed", type=int, default=42, help="Seed for deterministic tiny subset sampling")
    return parser


def parse_args():
    parser = build_parser()
    args = parser.parse_args()
    defaults = {
        action.dest: action.default
        for action in parser._actions
        if action.dest != "help"
    }
    return args, defaults


def resolve_dataset_label(dataset_name: str, args) -> str:
    if dataset_name == "custom":
        if not args.custom_data_dir:
            raise ValueError("--custom_data_dir is required when using --datasets custom")
        return os.path.basename(os.path.abspath(os.path.expanduser(args.custom_data_dir.rstrip(os.sep))))
    return dataset_name


def get_dataset_loaders(dataset_name: str, batch_size: int, args):
    if dataset_name == "custom":
        return ImageFolder_dataloaders(
            data_dir=args.custom_data_dir,
            batch_size=batch_size,
            val_split=args.custom_val_split,
            test_split=args.custom_test_split,
            seed=args.custom_split_seed,
        )
    if dataset_name == "MNIST":
        return MNIST_dataloaders(batch_size)
    if dataset_name == "GT43":
        return GTSRB_dataloaders(batch_size)
    if dataset_name in PLACES_CLASS_LISTS:
        return PLACES_dataloaders(batch_size=batch_size, class_list=PLACES_CLASS_LISTS[dataset_name])
    if dataset_name == "Flowers":
        return Flowers102_dataloaders(batch_size)
    if dataset_name == "Caltech":
        return Caltech101_dataloaders(batch_size)
    if dataset_name == "Cars":
        return Cars196_dataloaders(batch_size)
    if dataset_name == "FGVCAircraft":
        return FGVC_Aircraft_dataloaders(batch_size)
    if dataset_name == "EuroSAT":
        return EuroSAT_dataloaders(batch_size)
    if dataset_name == "DTD":
        return DTD_dataloaders(batch_size)
    if dataset_name == "SUN":
        return SUN397_dataloaders(batch_size)
    if dataset_name == "oxfordpets":
        return OxfordPets_dataloaders(batch_size)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def load_dataset_with_console_policy(dataset_name: str, batch_size: int, args):
    if args.verbose:
        return get_dataset_loaders(dataset_name, batch_size, args)
    with contextlib.redirect_stdout(io.StringIO()):
        return get_dataset_loaders(dataset_name, batch_size, args)


def build_model(model_name: str, num_classes: int, *, pretrained=True):
    if model_name == "vgg16":
        return VGG16(num_classes=num_classes, pretrained=pretrained), 512
    if model_name == "resnet50":
        return ResNet50(num_classes=num_classes, pretrained=pretrained), 2048
    raise ValueError(f"Unknown model {model_name}")


def get_class_names(dataset, num_classes):
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    names = getattr(dataset, "classes", getattr(dataset, "class_list", None))
    if names is not None and len(names) == num_classes:
        return [str(name) for name in names]
    return [str(index) for index in range(num_classes)]


def get_inference_preprocessing(dataset):
    while isinstance(dataset, torch.utils.data.Subset):
        dataset = dataset.dataset
    operations = getattr(getattr(dataset, "transform", None), "transforms", ())
    preprocessing = []
    for operation in operations:
        if isinstance(operation, T.Resize):
            preprocessing.append({
                "operation": "resize",
                "size": operation.size,
                "interpolation": operation.interpolation.name,
                "max_size": operation.max_size,
                "antialias": operation.antialias,
            })
        elif isinstance(operation, T.ToTensor):
            preprocessing.append({"operation": "tensor"})
        elif isinstance(operation, T.Normalize):
            preprocessing.append({
                "operation": "normalize",
                "mean": list(operation.mean),
                "std": list(operation.std),
            })
    return preprocessing


LOSS_FUNCTIONS = {
    "calculate_sparsity_loss2": calculate_sparsity_loss2,
    "calculate_sparsity_loss4": calculate_sparsity_loss4,
}


def zero_sparsity_loss(f_out, threshold_tensor, targets, P, device):
    return torch.tensor(0.0, device=device)


def resolve_dataset_arg(args, parser_defaults, dataset_defaults, arg_name, dataset_section="training", dataset_key=None):
    dataset_key = dataset_key or arg_name
    current_value = getattr(args, arg_name)
    if current_value != parser_defaults[arg_name]:
        return current_value
    section_defaults = dataset_defaults.get(dataset_section, {})
    if dataset_key in section_defaults:
        return section_defaults[dataset_key]
    return current_value


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def resolve_threshold_config(args, parser_defaults, dataset_defaults):
    enabled = resolve_dataset_arg(
        args,
        parser_defaults,
        dataset_defaults,
        "threshold_enabled",
        dataset_section="threshold",
        dataset_key="enabled",
    )
    return {
        "enabled": str_to_bool(enabled),
        "alpha": resolve_dataset_arg(
            args,
            parser_defaults,
            dataset_defaults,
            "threshold_alpha",
            dataset_section="threshold",
            dataset_key="alpha",
        ),
        "gamma": resolve_dataset_arg(
            args,
            parser_defaults,
            dataset_defaults,
            "threshold_gamma",
            dataset_section="threshold",
            dataset_key="gamma",
        ),
    }


def get_k_for_dataset(dataset_name: str, experiment_cfg: dict) -> int:
    if dataset_name in experiment_cfg.get("k_overrides", {}):
        return experiment_cfg["k_overrides"][dataset_name]
    return get_dataset_defaults(dataset_name, experiment_cfg["id"]).get("training", {}).get("k", 5)


def build_params(args, parser_defaults, dataset_name: str, model_name: str, experiment_cfg: dict):
    dataset_defaults = get_dataset_defaults(dataset_name, experiment_cfg["id"])
    sparsity_loss_name = experiment_cfg["sparsity_loss"]
    params = {
        "model_name": model_name,
        "batch_size": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "batch_size"),
        "epochs": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "epochs"),
        "log_every": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "log_every"),
        "verbose": bool(args.verbose),
        "progress": not bool(args.no_progress),
        "lr": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "lr"),
        "l2": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "l2"),
        "decay_factor": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "decay_factor"),
        "patience": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "patience"),
        "alpha": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "alpha"),
        "beta": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "beta"),
        "lambda_ebp": resolve_dataset_arg(args, parser_defaults, dataset_defaults, "lambda_ebp"),
        "tiny": str(args.tiny or str_to_bool(resolve_dataset_arg(args, parser_defaults, dataset_defaults, "tiny_enabled", dataset_section="tiny", dataset_key="enabled"))),
        "K": args.k if args.k is not None else get_k_for_dataset(dataset_name, experiment_cfg),
        "sparsity_loss_fn": sparsity_loss_name,
        "random_K": str(experiment_cfg["random_k"]),
    }
    if experiment_cfg["alpha_override"] is not None:
        params["alpha"] = experiment_cfg["alpha_override"]
    if experiment_cfg.get("beta_override") is not None:
        params["beta"] = experiment_cfg["beta_override"]
    if experiment_cfg["trainer_mode"] == "supcon":
        params["beta_supcon"] = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "beta_supcon")
        params["gamma_sparsity"] = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "gamma_sparsity")
        params["delta_entropy"] = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "delta_entropy")
    return params


def params_to_str(params) -> str:
    return "".join(f"_{value}" for value in params.values())


def build_tensorboard_dirs(run_dir: str) -> dict:
    return {
        "train": os.path.join(run_dir, "tensorboard"),
        "hparams": os.path.join(run_dir, "tensorboard_hparams"),
    }


def log_run_metadata(writer, experiment_cfg: dict, run_manifest: dict) -> None:
    writer.add_text("run/experiment_id", experiment_cfg["id"])
    writer.add_text("run/experiment_description", experiment_cfg["description"])
    writer.add_text("run/config_json", json.dumps(run_manifest, indent=2, sort_keys=True))


def make_activation_targets(train_loader, model, params, num_classes, num_filters, device, experiment_cfg):
    mode = experiment_cfg["filter_target_mode"]
    if mode == "random_k":
        targets = torch.zeros(num_classes, num_filters, device=device)
        for class_index in range(num_classes):
            indices = torch.randperm(num_filters)[: params["K"]]
            targets[class_index, indices] = 1.0
        return targets
    if mode == "ebp":
        return compute_probs_ebp(
            train_loader,
            model,
            num_classes,
            num_filters,
            device,
            params["K"],
        ).to(device)
    if mode == "none":
        return None
    return compute_probs(train_loader, model, params, num_classes, device).to(device)


def maybe_compute_threshold(train_loader, model, device, params, experiment_cfg):
    threshold_cfg = params["threshold"]
    if not threshold_cfg["enabled"]:
        return None
    return calculate_threshold(
        train_loader=train_loader,
        model=model,
        device=device,
        params=params,
        alpha=threshold_cfg["alpha"],
        gamma=threshold_cfg["gamma"],
    )


def run_training_experiment(
    args,
    experiment_cfg: dict,
    train_loader,
    val_loader,
    model,
    params,
    criterion,
    optimizer,
    scheduler,
    writer,
    checkpoints_path: str,
    device,
    num_classes: int,
    num_filters: int,
):
    log_line(
        f"[train] preparing training mode={experiment_cfg['trainer_mode']} "
        f"loss={experiment_cfg['sparsity_loss']} random_k={experiment_cfg['random_k']}"
    )
    activation_targets = make_activation_targets(
        train_loader,
        model,
        params,
        num_classes,
        num_filters,
        device,
        experiment_cfg,
    )
    threshold_tensor = maybe_compute_threshold(train_loader, model, device, params, experiment_cfg)
    sparsity_loss_fn = LOSS_FUNCTIONS[experiment_cfg["sparsity_loss"]]
    trainer_mode = experiment_cfg["trainer_mode"]

    if trainer_mode == "exp2":
        return train_exp2(
            train_loader,
            val_loader,
            model,
            params,
            0,
            criterion,
            sparsity_loss_fn,
            optimizer,
            writer,
            1,
            scheduler,
            checkpoints_path,
            device,
            num_classes,
        )

    if trainer_mode == "supcon":
        gate_head = GateHeadWithSupCon(
            C=num_filters,
            tau_gate=3.0,
            tau_contrast=0.1,
            momentum=0.99,
            rho=0.10,
            use_running_stats_for_z=False,
        ).to(device)
        return train_supcon(
            train_loader,
            val_loader,
            model,
            gate_head,
            params,
            0,
            criterion,
            optimizer,
            writer,
            scheduler,
            checkpoints_path,
            device,
            threshold_tensor=None,
            P=None,
        )

    if trainer_mode == "vanilla":
        return train(
            train_loader,
            val_loader,
            model,
            params,
            0,
            criterion,
            zero_sparsity_loss,
            optimizer,
            writer,
            1,
            scheduler,
            checkpoints_path,
            device,
            threshold_tensor=None,
            P=None,
        )

    if trainer_mode == "ebp":
        return train_ebp(
            train_loader,
            val_loader,
            model,
            params,
            0,
            criterion,
            optimizer,
            writer,
            1,
            scheduler,
            checkpoints_path,
            device,
            activation_targets,
            lambda_ebp=params["lambda_ebp"],
        )

    return train(
        train_loader,
        val_loader,
        model,
        params,
        0,
        criterion,
        sparsity_loss_fn,
        optimizer,
        writer,
        1,
        scheduler,
        checkpoints_path,
        device,
        threshold_tensor,
        activation_targets,
    )


def log_final_metrics(train_writer, hparams_writer, params, val_loader, test_loader, model, device):
    final_val_acc = float(evaluate(val_loader, model, device, progress=params.get("progress", True)))
    final_test_acc = float(evaluate(test_loader, model, device, progress=params.get("progress", True)))

    train_writer.add_text("final val accuracy", f"{final_val_acc}")
    train_writer.add_text("final test accuracy", f"{final_test_acc}")
    train_writer.add_scalar("final/val_acc", final_val_acc, 1)
    train_writer.add_scalar("final/test_acc", final_test_acc, 1)
    hparams_writer.add_hparams(
        tensorboard_hparams(params),
        {
            "hparam/val_acc": final_val_acc,
            "hparam/test_acc": final_test_acc,
        },
    )

    print(f"[final] val_acc={final_val_acc:.4f} test_acc={final_test_acc:.4f}", flush=True)
    return {
        "final_val_acc": final_val_acc,
        "final_test_acc": final_test_acc,
    }


def tensorboard_hparams(params):
    hparams = {}
    for key, value in params.items():
        if isinstance(value, (int, float, str, bool, torch.Tensor)):
            hparams[key] = value
        else:
            hparams[key] = json.dumps(value, sort_keys=True)
    return hparams


def load_best_checkpoint_for_final_metrics(model, checkpoint_info, device):
    checkpoint_path = checkpoint_info.get("best_checkpoint") or checkpoint_info.get("latest_checkpoint")
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint available for final metrics: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint_path


def main():
    args, parser_defaults = parse_args()
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    experiment_cfg = load_experiment_config(args.config, args.experiment, args.exp_num)
    if args.run_start < 1:
        raise ValueError("--run_start must be at least 1")
    execution = create_execution_metadata(args.execution_id)
    model_name = args.model.lower()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pin_memory = torch.cuda.is_available()

    os.makedirs(repo_path("exp_logs"), exist_ok=True)
    with open(repo_path("exp_logs", f"{experiment_cfg['display_name']}.txt"), "w") as handle:
        handle.write(experiment_cfg["description"])

    log_line(
        f"[setup] experiment={experiment_cfg['id']} model={model_name} "
        f"datasets={','.join(args.datasets)} execution_id={execution['execution_id']}"
    )
    log_line(
        f"[setup] device={device} seed={args.seed} "
        f"epochs={args.epochs} batch_size={args.batch_size} workers={args.num_workers}"
    )
    for dataset_name in args.datasets:
        dataset_label = resolve_dataset_label(dataset_name, args)
        dataset_defaults = get_dataset_defaults(dataset_label, experiment_cfg["id"])
        dataset_seed = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "seed")
        set_seed(dataset_seed)
        log_line(f"[dataset] {dataset_label}")
        params = build_params(args, parser_defaults, dataset_label, model_name, experiment_cfg)
        params["threshold"] = resolve_threshold_config(args, parser_defaults, dataset_defaults)
        params_str = params_to_str(params)
        runs_for_dataset = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "runs")
        num_workers = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "num_workers")
        tiny_enabled = args.tiny or str_to_bool(resolve_dataset_arg(args, parser_defaults, dataset_defaults, "tiny_enabled", dataset_section="tiny", dataset_key="enabled"))
        tiny_train_samples = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "tiny_train_samples", dataset_section="tiny", dataset_key="train_samples")
        tiny_val_samples = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "tiny_val_samples", dataset_section="tiny", dataset_key="val_samples")
        tiny_test_samples = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "tiny_test_samples", dataset_section="tiny", dataset_key="test_samples")
        tiny_seed = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "tiny_seed", dataset_section="tiny", dataset_key="seed")
        custom_val_split = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "custom_val_split", dataset_section="custom_data", dataset_key="val_split")
        custom_test_split = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "custom_test_split", dataset_section="custom_data", dataset_key="test_split")
        custom_split_seed = resolve_dataset_arg(args, parser_defaults, dataset_defaults, "custom_split_seed", dataset_section="custom_data", dataset_key="split_seed")

        run_stop = args.run_start + runs_for_dataset
        for run_position, run in enumerate(range(args.run_start, run_stop), start=1):
            run_start = time.time()
            run_seed = dataset_seed + run - 1 if args.increment_run_seed else dataset_seed
            if args.increment_run_seed:
                set_seed(run_seed)
            log_line(
                f"[run {run_position}/{runs_for_dataset}] run_number={run} seed={run_seed} "
                f"{dataset_label} {experiment_cfg['id']} {model_name}"
            )
            args.custom_val_split = custom_val_split
            args.custom_test_split = custom_test_split
            args.custom_split_seed = custom_split_seed
            train_loader, val_loader, test_loader, num_classes, class_weights = load_dataset_with_console_policy(
                dataset_name, params["batch_size"], args
            )
            train_loader = rebuild_dataloader(train_loader, shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
            val_loader = rebuild_dataloader(val_loader, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
            test_loader = rebuild_dataloader(test_loader, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)
            log_line(
                f"[data] train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
                f"test={len(test_loader.dataset)} classes={num_classes}"
            )

            if tiny_enabled:
                train_loader = subset_dataloader(
                    train_loader,
                    max_samples=tiny_train_samples,
                    seed=tiny_seed,
                    shuffle=True,
                )
                val_loader = subset_dataloader(
                    val_loader,
                    max_samples=tiny_val_samples,
                    seed=tiny_seed + 1,
                    shuffle=False,
                )
                test_loader = subset_dataloader(
                    test_loader,
                    max_samples=tiny_test_samples,
                    seed=tiny_seed + 2,
                    shuffle=False,
                )
                log_line(
                    f"[data] tiny mode enabled -> train={len(train_loader.dataset)} "
                    f"val={len(val_loader.dataset)} test={len(test_loader.dataset)}"
                )

            run_dir = build_run_dir(
                experiment_cfg["id"],
                dataset_label,
                model_name,
                run,
                run_seed,
                execution["execution_id"],
            )
            os.makedirs(run_dir, exist_ok=True)
            checkpoints_path = os.path.join(run_dir, "checkpoints")
            legacy_checkpoints_path = os.path.join(
                repo_path("model_checkpoints"),
                experiment_cfg["display_name"],
                dataset_label,
                str(run),
                params_str,
            )
            ensure_checkpoint_dir_available(checkpoints_path)
            data_split_info = save_data_split_manifest(run_dir, train_loader, val_loader, test_loader)

            model, num_filters = build_model(model_name, num_classes)
            model.to(device)
            log_verbose(args, f"[model] num_filters={num_filters} checkpoint_dir={checkpoints_path}")

            optimizer = Adam(model.parameters(), lr=params["lr"], weight_decay=params["l2"])
            criterion = CrossEntropyLoss(weight=class_weights.to(device))
            scheduler = ReduceLROnPlateau(
                optimizer,
                factor=params["decay_factor"],
                patience=params["patience"],
            )

            tb_dirs = build_tensorboard_dirs(run_dir)
            writer = SummaryWriter(tb_dirs["train"])
            hparams_writer = SummaryWriter(tb_dirs["hparams"])
            initial_checkpoint_info = checkpoint_metadata(checkpoints_path)
            run_manifest = {
                "experiment": experiment_cfg,
                "cli_args": vars(args),
                "effective_dataset_defaults": dataset_defaults,
                "dataset_name": dataset_name,
                "dataset_label": dataset_label,
                "model_name": model_name,
                "class_names": get_class_names(train_loader.dataset, num_classes),
                "inference_preprocessing": get_inference_preprocessing(test_loader.dataset),
                "run": run,
                "seed": run_seed,
                "execution": execution,
                "params": params,
                "tensorboard": tb_dirs,
                "data_split": data_split_info,
                **initial_checkpoint_info,
                "legacy_artifacts": {
                    "checkpoints_dir": legacy_checkpoints_path,
                },
            }
            save_json(os.path.join(run_dir, "config.json"), run_manifest)
            log_run_metadata(writer, experiment_cfg, run_manifest)
            log_line(f"[artifacts] run_dir={run_dir}")
            log_verbose(args, f"[artifacts] checkpoint_dir={checkpoints_path}")

            try:
                checkpoint_info = run_training_experiment(
                    args,
                    experiment_cfg,
                    train_loader,
                    val_loader,
                    model,
                    params,
                    criterion,
                    optimizer,
                    scheduler,
                    writer,
                    checkpoints_path,
                    device,
                    num_classes,
                    num_filters,
                )
                selected_checkpoint = load_best_checkpoint_for_final_metrics(model, checkpoint_info, device)
                run_manifest.update(checkpoint_info)
                run_manifest["selected_checkpoint"] = selected_checkpoint
                save_json(os.path.join(run_dir, "config.json"), run_manifest)
                metrics = log_final_metrics(writer, hparams_writer, params, val_loader, test_loader, model, device)
                save_json(
                    os.path.join(run_dir, "metrics.json"),
                    {
                        **metrics,
                        **checkpoint_info,
                        "selected_checkpoint": selected_checkpoint,
                        "experiment_id": experiment_cfg["id"],
                        "dataset_label": dataset_label,
                        "model_name": model_name,
                        "run": run,
                        "seed": run_seed,
                        "execution": execution,
                        "params": params,
                        "data_split": data_split_info,
                        "effective_dataset_defaults": dataset_defaults,
                        "legacy_artifacts": {
                            "checkpoints_dir": legacy_checkpoints_path,
                        },
                    },
                )
                log_line(f"[done] training + final metrics saved in {format_seconds(time.time() - run_start)}")
            finally:
                writer.close()
                hparams_writer.close()


if __name__ == "__main__":
    main()
