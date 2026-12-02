# DDN: Dual-modal Dual-path Network for Event-based Motion Deblurring

Official PyTorch implementation of **DDN** (Dual-modal Dual-path Network), an
event-based single-image motion deblurring method. The framework uses a dual-path
encoder-decoder (DPM) and an Event-Supervised Image Reconstruction (ESIR) module
with bidirectional cross-modal co-purification.

This repository is the reproducible release accompanying the manuscript. It
contains the training/evaluation code, ablation variants, dataset-preparation
scripts, metric scripts, configuration files, example logs, and the pretrained
model download link.

## Results overview

| Dataset | PSNR (dB) | SSIM |
| --- | --- | --- |
| GoPro (synthetic) | 35.79 | 0.981 |
| REBlur (real) | 38.24 | 0.982 |

## Repository layout

```
.
├── model.py                  # full DDN model (docx version)
├── Transformer.py            # attention / transformer building blocks
├── Dataset.py                # h5 dataset + data loading
├── train_lite.py             # training entry (full model)
├── test_lite.py              # evaluation entry (full model)
├── test_image_baseline.py    # image-only baseline evaluation
├── cfg.yml                   # training / evaluation configuration
├── metrics.py                # PSNR / SSIM metrics
├── list_splits.py            # generate exact train/test split list
├── split_GOPRO_list.txt      # exact GoPro train/test split
├── split_REBLUR_list.txt     # exact REBlur train/test split
├── baseline/                 # comparison methods (models only)
├── data_preparation/         # dataset preparation and event-voxel scripts
├── logs/                     # example training / evaluation logs
├── model_*.py                # ablation variants (with a __main__ FLOPs/params entry)
├── train_*.py / test_*.py    # ablation training / evaluation entries
├── requirements.txt          # pip dependencies
└── environment.yml           # conda environment
```

## Environment

Create a conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate ddn
```

or install dependencies with pip:

```bash
pip install -r requirements.txt
```

Key versions: Python 3.8, PyTorch 1.9.1, torchvision 0.10.1, NumPy 1.21.2.

## Dataset preparation

The raw datasets are not redistributed here. Download the original GoPro and
REBlur event/frame h5 files from the EFNet repository:

- https://github.com/AHupuJR/EFNet

Convert the raw event h5 files to voxel stacks (n=6 bins) with the scripts in
`data_preparation/`:

```bash
# GoPro (ESIM-simulated events)
python data_preparation/make_voxels_esim.py \
    --input_path /path/to/raw/gopro/event/h5 \
    --save_path /path/to/save/voxel/h5 \
    --voxel_method SCER_esim

# REBlur (real events)
python data_preparation/make_voxels_real.py \
    --input_path /path/to/raw/reblur/event/h5 \
    --save_path /path/to/save/voxel/h5 \
    --voxel_method SCER_real_data
```

The resulting dataset directory is expected to look like:

```
dataset/
├── GOPRO_stack/
│   ├── train/    # train h5 files
│   └── test/     # test h5 files
└── REBLUR/
    ├── train/
    └── test/
```

Set the dataset paths in `cfg.yml` (`datasets` and `val_datasets`) before
training. The exact train/test splits used in the paper are provided as
`split_GOPRO_list.txt` and `split_REBLUR_list.txt`. To regenerate a split list
from a local dataset directory, run:

```bash
python list_splits.py --dataset_dir /path/to/GOPRO_stack --output split_list.txt
```

## Pretrained models

Pretrained weights for the full DDN model are available at the following link
(code: `p66y`):

- https://pan.baidu.com/s/1JJRqE_j8I6JVKmVULAAr1A?pwd=p66y

Place the checkpoint under `checkpoint/` and update the `pre_trained_model`
variable in `test_lite.py` accordingly.

## Training and evaluation (full model)

Training (random seed defaults to 10; GPU ids and batch size can be set via
`--gpus` and `--batch` in the ablation training scripts, see below):

```bash
python train_lite.py -config cfg.yml
```

Evaluation:

```bash
python test_lite.py
```

Set `test_load_path` and `pre_trained_model` inside `test_lite.py` for the
dataset and checkpoint you want to evaluate.

## Ablation studies

Each ablation variant has its own model file and training/evaluation entry.
All variants keep depth, channels, loss, schedule and training data fixed; only
the ablated component changes.

| Table | Variant | Model file | Train entry | Test entry |
| --- | --- | --- | --- | --- |
| Table 3 | image-only (no dual path) | `model_image_only.py` | - | - |
| Table 3 | dual-path encoder only | `model_encoder_only.py` | - | - |
| Table 3 | full DPM | `model.py` | `train_lite.py` | `test_lite.py` |
| Table 4 | ESIR Case 1 (softmax mul) | `model_esir_cases.py` | - | - |
| Table 4 | ESIR Case 2 (concat conv) | `model_esir_cases.py` | - | - |
| Table 4 | ESIR Case 3 (event as Q) | `model_esir_cases.py` | - | - |
| Table 4 | ESIR Case 4 (image as Q) | `model_esir_cases.py` | - | - |
| Table 4 | full ESIR | `model.py` | `train_lite.py` | `test_lite.py` |
| Reviewer ablation | events in decoder only | `model_decoder_only.py` | `train_decoder_only.py` | `test_decoder_only.py` |
| Reviewer ablation | events in encoder only | `model_encoder_only.py` | - | - |

Training commands for the ablation variants that include a training entry:

```bash
# events in decoder only
python train_decoder_only.py -config cfg.yml --gpus 0,1,2,3 --batch 4
```

For the variants without a dedicated training entry, replace the `from model
import Model` import in `train_lite.py` with the corresponding model file, or
adapt one of the existing `train_*.py` scripts.

## Parameters and FLOPs

Each model file provides a `__main__` entry that prints its parameter count and
FLOPs via thop:

```bash
python model.py                # full DDN
python model_esir_cases.py     # Table 4 four cases
python model_image_only.py     # image-only
python model_encoder_only.py   # encoder-only
python model_decoder_only.py   # decoder-only
```

## Metrics

`metrics.py` provides `psnr_single`, `ssim_single`, `psnr_batch`, `ssim_batch`
for images in `[0, 1]` (data_range=1). The training and evaluation scripts use
the same definitions.

## Reproducibility notes

- **Random seed**: training scripts accept `--seed` (default `10`).
- **Configuration**: `cfg.yml` holds dataset paths, crop size, batch size,
  iteration count, optimizer and learning-rate settings.
- **Logs**: example training/evaluation logs are under `logs/`.
- **Release tags**: immutable tags (e.g. `v1.0`) mark the exact code version
  used for the reported results.

## License

This project is released for research purposes.
