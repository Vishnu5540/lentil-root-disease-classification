# Lentil Root Disease Classification

**Lentil Aphanomyces Root Rot Severity Classification using Deep Learning**

A research project comparing deep learning architectures for classifying Aphanomyces root rot severity in lentil root images using the Root2 dataset.

## Project Overview

Aphanomyces root rot is an important disease affecting lentil production. This project investigates automated image-based classification of lentil root disease severity into three categories:

1. Resistant
2. Partially Resistant
3. Susceptible

The study compares four deep learning architectures using a fixed, group-aware training, validation, and test split.

## Dataset

This project uses the **Root2 dataset** published by Marzougui et al. (2020).

- **Paper:** [Generalized linear model with elastic net regularization and convolutional neural network for evaluating Aphanomyces root rot severity in lentil](https://doi.org/10.34133/2020/2393062)
- **Dataset:** [Zenodo record](https://doi.org/10.5281/zenodo.4018168)

The original dataset contains images from LSP 2017, LSP 2018, and RIL 2018 experiments.

### Three-class mapping

| Class | Original root ratings |
|---|---|
| Resistant | 0.0, 0.5, 1.0 |
| Partially Resistant | 2.5 |
| Susceptible | 4.0, 4.5, 5.0 |

Images with ratings 1.5, 2.0, 3.0, and 3.5 are excluded.

After filtering, the dataset contains **3,275 images**.

### Dataset split

The split is group-aware, using the combination of experiment and lentil identifier to keep the same group from appearing across different splits.

| Split | Images |
|---|---:|
| Training | 2,296 |
| Validation | 512 |
| Test | 467 |
| **Total** | **3,275** |

Test-set class distribution:

| Class | Images |
|---|---:|
| Resistant | 184 |
| Partially Resistant | 106 |
| Susceptible | 177 |
| **Total** | **467** |

The split manifest is:

`data/processed/manifests/root2_three_class_split_manifest_seed42.csv`

Dataset images and processed data are not included in this GitHub repository. Obtain the dataset from the original source and prepare the expected project data files before running the pipeline.

## Methodology

### Image preprocessing

- Convert images to RGB.
- Resize while preserving aspect ratio.
- Pad images to 224 × 224 pixels.
- Convert images to tensors.
- Normalize using ImageNet mean and standard deviation.

### Training augmentation

Training images use:

- Random horizontal flipping.
- Random rotation.
- Color jitter.

Validation and test images do not use training augmentation.

### Models compared

The final four-model comparison includes:

- ResNet50
- EfficientNet-B0
- DenseNet201
- Swin-Tiny

### Training approach

The implementation includes:

- ImageNet-pretrained model initialization.
- Weighted cross-entropy loss.
- AdamW optimizer.
- Mixed-precision training.
- Gradient accumulation.
- Early stopping.
- Model selection using validation Macro-F1.
- Fixed random seed configuration.

The main configuration is stored in:

`configs/training_config.json`

**Important:** Running training for an existing experiment can overwrite its training log and model checkpoints. Do not run training commands against completed experiment directories unless you intentionally want to replace those outputs.

## Final Test Results

All four models were evaluated on the same 467-image test set.

| Model | Accuracy (%) | Macro Precision | Macro Recall | Macro-F1 | Macro AUC |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 89.51 | 0.8808 | 0.8730 | 0.8763 | 0.9629 |
| EfficientNet-B0 | 88.44 | 0.8669 | 0.8724 | 0.8687 | 0.9612 |
| DenseNet201 | 89.72 | 0.8810 | 0.8847 | 0.8820 | 0.9657 |
| Swin-Tiny | **91.65** | **0.9032** | **0.9029** | **0.9030** | **0.9725** |

Swin-Tiny achieved the highest observed aggregate metrics in this comparison. This is the best observed result on this test set, not proof of universal superiority.

The Partially Resistant class remains more difficult to classify than the other two classes.

## Statistical and Error Analysis

The final comparison includes:

- Class-wise performance metrics.
- Confusion matrices.
- Image-level test predictions.
- Paired model comparison.
- Group-level cluster bootstrap analysis.

Bootstrap confidence intervals and paired statistical test results are saved in:

`experiments/final_four_model_comparison/`

The cluster bootstrap analysis uses test groups defined by experiment and lentil identifier. Statistical results should be interpreted alongside their confidence intervals and test results.

## Repository Contents

Important project files and directories include:

```text
.
├── configs/
│   └── training_config.json
├── data/
│   └── processed/
│       └── manifests/
├── experiments/
│   └── final_four_model_comparison/
│       ├── error_analysis/
│       ├── cluster_bootstrap_analysis.csv
│       ├── cluster_bootstrap_analysis.json
│       ├── four_model_comparison.csv
│       ├── paired_statistical_analysis.csv
│       ├── paired_statistical_analysis.json
│       └── evaluation_summary.json
└── src/
    ├── dataset.py
    ├── models.py
    ├── train.py
    └── evaluate_swin_t.py
```

This is a list of key files, not a complete listing of the repository.

## Software and Hardware

The project uses:

- Python 3.12
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Pillow

Training requires a CUDA-capable GPU and a compatible PyTorch CUDA build.

## Installation

Use Python 3.12 or a compatible Python environment.

### 1. Clone the repository

```bash
git clone https://github.com/Vishnu5540/lentil-root-disease-classification.git
cd lentil-root-disease-classification
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install PyTorch and Torchvision

Install CUDA-compatible PyTorch and Torchvision builds for your system using the official installation selector:

https://pytorch.org/get-started/locally/

### 4. Install the remaining dependencies

```bash
python -m pip install -r requirements.txt
```

The requirements file records package versions from the current development environment. They may differ from those used for the original training experiments.

## Reproducibility Notes

The project preserves the dataset split manifest, configuration, comparison metrics, predictions, and statistical analysis outputs.

Important limitations:

- The original Swin-Tiny epoch-5 checkpoint used for the reported final comparison is no longer available.
- Saved test predictions and comparison artifacts remain available, but the original Swin-Tiny result cannot currently be reproduced from that original checkpoint.
- The source script used to generate the cluster-bootstrap and paired statistical analysis outputs is not retained in the repository.
- The original dataset images are not included in the repository and must be obtained from the published dataset source.

These limitations distinguish preserved experimental evidence from results that can be independently regenerated using the current repository.

## Citation

If you use the Root2 dataset, please cite the original publication:

Marzougui et al. (2020). *Generalized linear model with elastic net regularization and convolutional neural network for evaluating Aphanomyces root rot severity in lentil*. Plant Phenomics.

https://doi.org/10.34133/2020/2393062

Dataset DOI: https://doi.org/10.5281/zenodo.4018168

## Author

**M. Vishnu**

Department of Artificial Intelligence and Machine Learning

Mohan Babu University, Tirupati, India
