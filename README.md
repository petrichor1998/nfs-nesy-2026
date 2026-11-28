# Class-Specific Sparse Filters for Neuro-Symbolic Rule Extraction

Companion code for *Improving Interpretability and Accuracy in Neuro-Symbolic Rule Extraction Using Class-Specific Sparse Filters*, by Parth Padalkar, Jaeseong Lee, Shiyi Wei, and Gopal Gupta (NeSy 2026). [Preprint](https://arxiv.org/abs/2501.16677).

Train an ImageNet-pretrained CNN, binarize its final convolutional filter activations, and learn a rule set with the hosted FOLD-SE-M API.

**Live FOLD-SE-M verification is pending because registration returned an error.** You can train and evaluate CNNs, export binary filter tables, make CNN predictions, and view heatmaps without an API account. Hosted rule learning and rule predictions have been smoke-tested with mocked responses.

## Install

From the repository root, create a Python 3.10 environment. A CUDA GPU is recommended for the full tables. Training also runs on CPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a CPU-only installation, install the pinned PyTorch pair from the CPU index before installing the requirements.

```bash
python -m pip install torch==2.10.0+cpu torchvision==0.25.0+cpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The first training run downloads ImageNet weights through TorchVision. Follow the [dataset download and layout instructions](DATASETS.md) before running a paper dataset.

## Try the CPU smoke test

From the repository root, run this after installing dependencies.

```bash
python scripts/smoke_test.py
```

This creates a tiny synthetic dataset, trains VGG16 for one epoch on CPU, evaluates its held-out split, exports binary filter tables, and generates a CNN prediction and an HTML heatmap gallery. Open the gallery path printed at the end. The results are saved under `runs/`. Allow about 4 GB for checkpoints and TorchVision ImageNet weights. TorchVision downloads the weights on the first run if they are absent.

## FOLD-SE-M access

When registration works again, request an API account on the [FOLD-SE-M service](http://ec2-52-0-60-249.compute-1.amazonaws.com/foldse-api/). The registration page uses HTTP. Use a dedicated API password. If the provider gives you an HTTPS base URL, use it for API requests. The client appends `/auth/foldmodel_multicategory/` for training and `/auth/foldmodel_multicategory_json/` for evaluation. Set credentials in your shell before extraction.

```bash
read -rp 'FOLD-SE-M HTTPS base URL: ' FOLDSEM_API_URL
read -rp 'FOLD-SE-M username: ' FOLDSEM_USERNAME
read -rsp 'FOLD-SE-M password: ' FOLDSEM_PASSWORD
printf '\n'
export FOLDSEM_API_URL FOLDSEM_USERNAME FOLDSEM_PASSWORD
```

The provider also serves the API over plain HTTP. If you choose to send dedicated API credentials over that connection, set the following variables in addition to your username and password.

```bash
export FOLDSEM_API_URL=http://ec2-52-0-60-249.compute-1.amazonaws.com
export FOLDSEM_ALLOW_HTTP=1
```

CNN training is local and needs no API account. Rule extraction sends the binary filter activations and class IDs for the train, validation, and test sets to the configured service. The service returns the rule set, model, and evaluation metrics.

## Reproduce the paper experiments

Use `--train-only` to produce CNN checkpoints and held-out CNN metrics while the API is unavailable. The full commands below also require working FOLD-SE-M credentials.

```bash
python run_experiment.py --dataset P3.1 --method nfs
```

By default this trains five 100-epoch runs, extracts rules from each, and writes an execution summary. Keep the printed execution directory for later use.

| Paper result | Datasets | Methods | Backbone |
| --- | --- | --- | --- |
| Table 1 | `P2 P3.1 P3.2 P3.3 P5 P10 GT43` | `nf nfe nfs` | VGG16 |
| Table 2 | `P2 P3.1 P3.2 P3.3 P5 P10 GT43` | `nfs_ab1 nfs_ab2 nfs_ab3` and the Table 1 `nfs` runs | VGG16 |
| Table 3 | `DTD oxfordpets Flowers` | `nfe nfs` | ResNet50 |

```bash
for dataset in P2 P3.1 P3.2 P3.3 P5 P10 GT43; do
  for method in nf nfe nfs nfs_ab1 nfs_ab2 nfs_ab3; do
    python run_experiment.py --dataset "$dataset" --method "$method" || exit 1
  done
done
for dataset in DTD oxfordpets Flowers; do
  for method in nfe nfs; do
    python run_experiment.py --dataset "$dataset" --method "$method" || exit 1
  done
done
```

The presets follow Appendices A and B for the reported training and FOLD-SE-M hyperparameters. The release uses seeds 42–46, the best validation checkpoint by default, and an EBP penalty weight of 0.001 from the original training default. Exact published numbers also depend on historical data ordering, checkpoint selection, hardware, and the hosted learner version. The historical Table 3 NFE checkpoints and exact training recipe could not be recovered. Its commands follow Appendix B and their results have yet to be verified against the published rows. For P10, the release follows the existing extraction pipeline's 10% confidence selection for NF, NFS, AB1 and AB3. ERIC values are external baselines. The NF training metrics provide the vanilla CNN column. The sections below cover the filter overlays in Figure 3 and the semantic predicate labels in Appendix C.

### Train and extract separately

You can train the checkpoints and export the filter tables while waiting for API access.

```bash
python run_experiment.py --dataset P3.1 --method nfs --train-only

# Use the execution directory printed above.
execution_dir="runs/nfs/p3-1/vgg16/REPLACE_WITH_EXECUTION_ID"
for run_dir in "$execution_dir"/run*; do
  python generate_results.py --run-dir "$run_dir" --tables-only || exit 1
done
python scripts/aggregate_execution.py "$execution_dir"
```

Once the API is available, rerun `generate_results.py` without `--tables-only` to learn and evaluate rules. Use `--checkpoint latest` to extract from final-epoch weights or `--top-filter-images 10` for filter activation overlays. Rule outputs are under `rule_extraction/` in each run, including `rules.txt`, `rules_raw.txt`, `foldsem_model.json`, filter tables and `metrics.json`. The execution summary reports mean and sample standard deviation across runs. Compare `final_test_acc`, `rule_accuracy.test`, and `program_size` to the paper's CNN accuracy, rule accuracy, and rule-set size, respectively. Rule accuracy follows the API's returned scale.

## View filter heatmaps

These commands use your saved checkpoint and split. Set `run_dir` to the path of a single completed run, such as a `run1_seed42` directory. Open the printed `index.html` in a browser to compare the original, heatmap, and overlay. Use a new output directory for each gallery.

```bash
# Make a gallery from a checkpoint, before or after rule extraction.
python visualize_filters.py --run-dir "$run_dir" --filters 145 295 38 --top-k 3

# Use saved rules to select one filter per class, as in Figure 3.
python visualize_filters.py --run-dir "$run_dir" --figure-3 --output figure3

# Visualize every filter in the saved rules on held-out images.
python visualize_filters.py --run-dir "$run_dir" --split test --top-k 3
```

Figure 3 mode picks the first positive filter predicate in the first rule for each class. A class with no positive filter predicate in its first rule appears without images. For each selected filter, the gallery ranks images by the L2 norm of the feature-map entries. The default checkpoint matches the one used in rule extraction when rule metadata is available, and falls back to the best validation checkpoint.

## Label rules with concepts

Labeling runs locally and requires an existing `rule_extraction/rules.txt` for the run.

For the Places presets, download the [ADE20K full annotated dataset](https://groups.csail.mit.edu/vision/datasets/ADE20K/) and extract the version containing `images/ADE/training` with per-image JSON annotations and instance masks.

```bash
python label_filters.py --run-dir "$run_dir" --ade20k /path/to/ADE20K_2021_17_01
```

With your own annotated images, create a JSON array as shown below. Paths are relative to the JSON file. Each binary mask must match its image dimensions. Use black pixels for background and nonzero pixels for the concept. Multiple masks may name the same concept.

```json
[
  {
    "image": "images/example.png",
    "masks": [{"concept": "bed", "path": "masks/example_bed.png"}]
  }
]
```

```bash
python label_filters.py --run-dir "$run_dir" --masks annotations.json
```

The command ranks annotated images by filter activation and compares the above-median positive region of each top feature map with the concept masks. It writes mean IoU scores and selected labels to `semantic_labels/filter_concepts.json` and a readable program to `semantic_labels/rules_labeled.txt`. `--top-k` controls the number of annotated images per filter. `--margin` controls how close a concept's mean IoU must be to the highest score. Filters without a positive overlap keep their numeric predicate. The original rules and saved API model remain available for inference.

## Predict on a new image

```bash
# CNN and hosted rule predictions, plus a local heatmap gallery.
python predict.py --run-dir "$run_dir" --image sample.jpg

# Run the CNN and visualize its filters entirely locally.
python predict.py --run-dir "$run_dir" --image sample.jpg --cnn-only --filters 145 --output cnn_example
```

Prediction writes `prediction.json` and `index.html`. For a rule prediction, generate rules first with the current version so the extraction saves the filter thresholds and cutoff. For older rule outputs, retain a copy of the existing artifacts before re-extracting. The API receives only the binarized feature row and the saved rule model.

## Train on your own images

Prepare a classification dataset with at least two classes. Use the same class folder names in all three splits and put at least one image of every class in each split.

```text
my_images/
  train/cat/
  train/dog/
  val/cat/
  val/dog/
  test/cat/
  test/dog/
```

```bash
python run_experiment.py --dataset custom --data-dir /path/to/my_images \
  --method nfs --runs 1 --train-only
```

You can also put class directories directly under `my_images/`. The loader makes a stratified 80/10/10 split with a fixed seed. Use explicit splits for very small datasets or when splitting must respect groups such as subjects or recording sessions. Images are resized to 224 × 224. Custom class IDs are assigned in alphabetical folder order, starting at zero. Try a one-epoch training run first by adding `--epochs 1`. Use `--model resnet50` to select ResNet50 for a custom dataset or `--k` to set the number of class-specific filters.

## License

The companion code is available under the [MIT License](LICENSE). The hosted FOLD-SE-M service is governed by its provider's terms.
