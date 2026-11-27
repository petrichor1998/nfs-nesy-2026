# Dataset downloads

Run commands from the companion repository root. Put manually downloaded data under a separate data root.

```bash
export XAI_DATA_ROOT="$PWD/paper-data"
mkdir -p "$XAI_DATA_ROOT"
```

## Places365-Standard

From the [official Places365 download page](https://places2.csail.mit.edu/download.html), get the 256 × 256 **standard** training images (`train_256_places365standard.tar`, about 24 GB), validation images (`val_256.tar`), and file lists (`filelist_places365-standard.tar`). Allow disk space for both archives and extracted files.

Arrange the extracted files as follows. Preserve the letter and category subdirectories from the training archive.

```text
$XAI_DATA_ROOT/places365/
  train_256/data_256_standard/b/bathroom/*.jpg
  train_256/data_256_standard/b/bedroom/*.jpg
  train_256/data_256_standard/...
  val_256/Places365_val_*.jpg
  filelist_places365/places365_val.txt
```

| Preset | Categories |
| --- | --- |
| P2 | bathroom, bedroom |
| P3.1 | bathroom, bedroom, kitchen |
| P3.2 | desert_road, forest_road, street |
| P3.3 | desert_road, driveway, highway |
| P5 | bathroom, bedroom, kitchen, dining_room, living_room |
| P10 | bathroom, bedroom, kitchen, dining_room, living_room, home_office, office, waiting_room, conference_room, hotel_room |

The loader uses the supplied validation images for the selected classes and holds out 1,000 training-archive images per class for testing. The loaders use filesystem enumeration order for the historical Places365 and GT43 datasets. Keep the same extracted dataset in place between training and extraction so the saved indices identify the same images. Places loaders decode the selected images in RAM, so P10 can require substantial system memory.

## GT43 (GTSRB)

Use the training archive with the `GTSRB/Training` layout and 26,640 images. TorchVision's [GTSRB downloader](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html) retrieves this archive along with the official test images and labels from the [dataset authors' archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html).

```bash
python - <<'PY'
import os
from pathlib import Path
from shutil import copy2

from torchvision.datasets import GTSRB

root = Path(os.environ["XAI_DATA_ROOT"])
download_root = root / "downloads"
GTSRB(download_root, split="train", download=True)
GTSRB(download_root, split="test", download=True)
source = download_root / "gtsrb"
gtsrb = root / "GTSRB"
gtsrb.mkdir(exist_ok=True)
for name in ("Training", "Final_Test"):
    destination = gtsrb / name
    if not destination.exists():
        destination.symlink_to((source / "GTSRB" / name).resolve(), target_is_directory=True)
copy2(source / "GT-final_test.csv", gtsrb)
PY
```

For manual placement, use this layout. The loader reads the `*.ppm` files. Keep the test label CSV at the GTSRB root.

```text
$XAI_DATA_ROOT/GTSRB/
  Training/00000/*.ppm
  Training/.../...
  Final_Test/Images/*.ppm
  GT-final_test.csv
```

The loader splits the training partition 80/20 per class for train and validation and evaluates on the official test set.

## Appendix B datasets

TorchVision downloads these datasets automatically on the first run.

| Preset | Source | Local cache | Splits used |
| --- | --- | --- | --- |
| `DTD` | [Describable Textures Dataset](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | `datasets/dtd` | Partition 1 train, validation, test |
| `oxfordpets` | [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) | `datasets/oxford_pets` | Official test, with 10% of official trainval used for validation |
| `Flowers` | [Oxford Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) | `datasets/flowers102` | Official train, validation, test |

For manual downloads, extract the archives into the layout expected by the linked TorchVision dataset classes: [DTD](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.DTD.html), [OxfordIIITPet](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.OxfordIIITPet.html), and [Flowers102](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.Flowers102.html).

## Semantic predicate labeling

The visualization commands use the same images and saved splits as training. For Appendix C, get the full [ADE20K annotated dataset](https://groups.csail.mit.edu/vision/datasets/ADE20K/) with instance masks and per-image JSON files. Use the extracted directory containing `images/ADE/training/` as `--ade20k`. The Places presets select ADE20K scenes that match their classes. You can also use a custom mask manifest as described in the [README](README.md#label-rules-with-concepts).
