"""Run a one-epoch CPU smoke test on synthetic images without the FOLD-SE-M API."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")


def main():
    runs = ROOT / "runs"
    data = runs / f"smoke-{uuid4().hex[:12]}"
    data.mkdir(parents=True)
    for split in SPLITS:
        for label, color in (("blue", "royalblue"), ("orange", "darkorange")):
            directory = data / split / label
            directory.mkdir(parents=True)
            for index in range(2):
                image = Image.new("RGB", (64, 64), "white")
                ImageDraw.Draw(image).rectangle((8 + index, 8, 48, 48), fill=color)
                image.save(directory / f"{index}.png")

    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}

    def run(script, *args):
        subprocess.run([sys.executable, script, *args], cwd=ROOT, env=environment, check=True)

    run("run_experiment.py", "--dataset", "custom", "--data-dir", str(data),
        "--method", "nfs", "--model", "vgg16", "--epochs", "1", "--runs", "1",
        "--batch-size", "2", "--num-workers", "0", "--train-only")
    run_dir, = (runs / "nfs" / data.name / "vgg16").glob("*/run1_seed42")
    run("generate_results.py", "--run-dir", str(run_dir), "--tables-only")
    run("visualize_filters.py", "--run-dir", str(run_dir), "--filters", "0", "1", "--top-k", "2")
    run("predict.py", "--run-dir", str(run_dir), "--image", str(data / "test" / "blue" / "0.png"),
        "--cnn-only")

    for split in SPLITS:
        with (run_dir / "rule_extraction" / f"{split}_filters.csv").open(newline="") as file:
            header, *rows = csv.reader(file)
        if len(header) != 513 or len(rows) != 4 or any(
            len(row) != len(header) or set(row) - {"0", "1"} for row in rows
        ):
            raise RuntimeError(f"Unexpected filter table for the {split} split.")
    gallery = run_dir / "heatmaps_train" / "index.html"
    prediction = run_dir / "prediction_0" / "prediction.json"
    if not gallery.is_file() or not prediction.is_file():
        raise RuntimeError("The gallery or CNN prediction is missing.")
    with (run_dir / "metrics.json").open() as file:
        accuracy = json.load(file)["final_test_acc"]
    print(f"CPU smoke test passed. Synthetic test accuracy: {accuracy:.1%}")
    print(f"Open the gallery in a browser: {gallery}")


if __name__ == "__main__":
    main()
