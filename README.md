# Class-Specific Sparse Filters for Neuro-Symbolic Rule Extraction

Companion code for *Improving Interpretability and Accuracy in Neuro-Symbolic Rule Extraction Using Class-Specific Sparse Filters*, by Parth Padalkar, Jaeseong Lee, Shiyi Wei, and Gopal Gupta (NeSy 2026). [Preprint](https://arxiv.org/abs/2501.16677).

Train an ImageNet-pretrained CNN, binarize its final convolutional filter activations, and learn a rule set with the hosted FOLD-SE-M API.

## Install

From the repository root, create a Python 3.10 environment. A CUDA GPU is recommended for the full tables. Training also runs on CPU.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For a CPU-only installation, install the pinned PyTorch pair from the CPU index before installing the requirements.

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The first training run downloads ImageNet weights through TorchVision. Follow the [dataset download and layout instructions](DATASETS.md) before running a paper dataset.

## FOLD-SE-M access

Use the [original NeSyFOLD registration instructions](https://github.com/petrichor1998/nesyfold_codebase#nesyfold-code-base) to find the account registration page. Ask the API provider for the current HTTPS base URL. The client appends `/auth/foldmodel_multicategory/` for training and `/auth/foldmodel_multicategory_json/` for evaluation. Set credentials in your shell before extraction.

```bash
read -rp 'FOLD-SE-M HTTPS base URL: ' FOLDSEM_API_URL
read -rp 'FOLD-SE-M username: ' FOLDSEM_USERNAME
read -rsp 'FOLD-SE-M password: ' FOLDSEM_PASSWORD
printf '\n'
export FOLDSEM_API_URL FOLDSEM_USERNAME FOLDSEM_PASSWORD
```

The original NeSyFOLD client uses the legacy HTTP host below. Its current availability is unverified. If you have dedicated API credentials and choose to send them over plain HTTP, set these two variables in addition to your username and password.

```bash
export FOLDSEM_API_URL=http://foldse-loadbalancer-339280618.us-east-1.elb.amazonaws.com
export FOLDSEM_ALLOW_HTTP=1
```

CNN training is local and needs no API account. Rule extraction sends the binary filter activations and class IDs for the train, validation, and test sets to the configured service. The service returns the rule set, model, and evaluation metrics.

## Reproduce the paper experiments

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

The presets follow Appendices A and B for the reported training and FOLD-SE-M hyperparameters. The release uses seeds 42–46, the best validation checkpoint by default, and an EBP penalty weight of 0.001 from the original training default. Exact published numbers also depend on historical data ordering, checkpoint selection, hardware, and the hosted learner version. The historical Table 3 NFE checkpoints and exact training recipe could not be recovered. Its commands follow Appendix B and their results have yet to be verified against the published rows. For P10, the release follows the existing extraction pipeline's 10% confidence selection for NF, NFS, AB1 and AB3. ERIC values are external baselines. The NF training metrics provide the vanilla CNN column. For Appendix C semantic predicate labeling with segmentation masks, see the [original NeSyFOLD labeling workflow](https://github.com/petrichor1998/nesyfold_codebase#semantic-labeling-of-the-predicate-of-the-rule-set-generated).

### Train and extract separately

```bash
python run_experiment.py --dataset P3.1 --method nfs --train-only

# Use the execution directory printed above.
execution_dir="runs/nfs/p3-1/vgg16/REPLACE_WITH_EXECUTION_ID"
for run_dir in "$execution_dir"/run*; do
  python generate_results.py --run-dir "$run_dir" || exit 1
done
python scripts/aggregate_execution.py "$execution_dir"
```

Use `--tables-only` with `generate_results.py` to export CSVs locally. Use `--checkpoint latest` to extract from final-epoch weights or `--top-filter-images 10` for filter activation overlays. Rule outputs are under `rule_extraction/` in each run, including `rules.txt`, `rules_raw.txt`, `foldsem_model.json`, filter tables and `metrics.json`. The execution summary reports mean and sample standard deviation across runs. Compare `final_test_acc`, `rule_accuracy.test`, and `program_size` to the paper's CNN accuracy, rule accuracy, and rule-set size, respectively. Rule accuracy follows the API's returned scale.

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
  --method nfs --runs 1
```

You can also put class directories directly under `my_images/`. The loader makes a stratified 80/10/10 split with a fixed seed. Use explicit splits for very small datasets or when splitting must respect groups such as subjects or recording sessions. Images are resized to 224 × 224. Custom class IDs are assigned in alphabetical folder order, starting at zero. Try a one-epoch training run first by adding `--epochs 1 --train-only`. Use `--model resnet50` to select ResNet50 for a custom dataset or `--k` to set the number of class-specific filters.

## License

The companion code is available under the [MIT License](LICENSE). The hosted FOLD-SE-M service is governed by its provider's terms.
