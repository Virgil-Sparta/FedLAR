# FedLAR

PyTorch implementation of **FedLAR: Robust Learning with Historical Difficulty Estimation and Local Semantic Adaptation Resistance**.

## Overview

A high training loss can mean that a label is wrong or that a correctly labeled example is difficult. FedLAR uses the loss history to estimate difficulty, then asks a second question: when a model adapts to other examples on the same client, does it shift support away from the observed label and toward a stable alternative?

Each client keeps its own sample histories. FedLAR changes the weights in the local cross-entropy loss and leaves the observed labels unchanged. The server aggregates local models in proportion to the number of training samples on each participating client.

## Framework

[![FedLAR ranks historical losses and uses a probe trained on each fold to evaluate the other fold.](assets/Fig2-A.jpg)](assets/Fig2-A.jpg)

1. **[EMA-loss](src/fedlar/reweighting.py)** ranks the moving average of each sample's loss within its observed class on the client. Higher ranks receive lower base weights above the threshold. Classes with fewer than 20 eligible samples use client-wide ranks.
2. **[Context-LAR](src/fedlar/hc_lar.py)** initializes two temporary probes from the global model. Each adapts on examples from one fold and measures changes in class support on the other. The alternative class is fixed before probing. Neither probe is uploaded.
3. **[Delayed reweighting](src/fedlar/hc_lar_training.py)** combines the base weight with a multiplier from previous participations. The client keeps these weights fixed during training and saves new evidence afterward.

<details>
<summary>How confirmed evidence affects the next client participation</summary>

[![Previously stored actions determine the current weights. New evidence is committed after local training.](assets/Fig2-B.jpg)](assets/Fig2-B.jpg)

A client can skip communication rounds. If it confirms a conflict in round 90 and next participates in round 94, the new multiplier can first affect training in round 94. The sample indices in the two diagrams refer to separate examples.

</details>

## Requirements

Use Python 3.10 with a compatible pair of PyTorch and torchvision builds for your hardware. From the repository root, install the dependencies in [requirements.txt](requirements.txt):

```bash
python -m pip install -r requirements.txt
python train.py --help
```

Training uses the first visible CUDA device by default. Use `--gpu 1` to select the second GPU, or `--cpu` to run on CPU. Omit `--gpu` if a scheduler already sets `CUDA_VISIBLE_DEVICES`.

## Datasets

Prepare only the datasets you plan to use. The default layout is:

```text
data/
├── cifar10/
│   ├── cifar-10-batches-py/
│   └── CIFAR-10_human.pt
├── cifar100/
│   ├── cifar-100-python/
│   └── CIFAR-100_human.pt
└── clothing1m/
    ├── images/
    ├── noisy_train_key_list.txt
    ├── noisy_label_kv.txt
    ├── clean_test_key_list.txt
    └── clean_label_kv.txt
```

- **CIFAR-10 and CIFAR-100:** `--download` fetches the standard datasets. For local data, point `--data-root` at the parent of `cifar10/` and `cifar100/`, or set `FEDLAR_DATA_ROOT`. The command-line option takes precedence.
- **CIFAR-10N and CIFAR-100N:** supply the corresponding `*_human.pt` file separately, alongside the standard images. Use trusted copies of the original annotations. Synthetic noise experiments do not need these files.
- **Clothing1M:** provide the extracted images and four annotation files. The default training subset contains 64,000 images balanced by observed class. Its selection seed (`20261106`) is independent of the training seed. Evaluation uses the clean test split.

## Training

### CIFAR with synthetic noise

The first command runs the default CIFAR-10 experiment. The second uses pairwise noise on CIFAR-100. Omit `--download` if the data is already available.

```bash
python train.py --dataset cifar10 --noise symmetric --rate 0.4 --alpha 0.5 --seed 1 --download
python train.py --dataset cifar100 --noise pairflip --rate 0.4 --alpha 0.5 --seed 1 --download
```

`--rate` is the fraction of labels to corrupt within each client. `--alpha` controls the Dirichlet partition. Each command runs one seed. For three runs, repeat it with `--seed 2` and `--seed 3`.

### CIFAR with human annotations

Choose one annotation set per run. Do not pass `--rate` with human labels.

```bash
python train.py --dataset cifar10 --noise aggregate --seed 1
python train.py --dataset cifar10 --noise worst --seed 1
python train.py --dataset cifar100 --noise noisy --seed 1
```

### Clothing1M

```bash
python train.py --dataset clothing1m --data-root data/clothing1m --seed 1
```

The ResNet-50 backbone starts from ImageNet weights with a new 14-class head. For offline training, add `--weights /path/to/resnet50-0676ba61.pth`. Clothing1M uses its own labels and does not accept `--download`, `--noise` or `--rate`.

### Checkpoints

Each run writes its configuration, round metrics, `checkpoint.pt` and `summary.json` to a separate directory under `outputs/`. Set `--out` to change the parent directory. Checkpoints are saved every 10 rounds and at the final round. Repeat the same command to resume an interrupted run. Completed runs are skipped.

## Experimental settings

The defaults are in [cifar.yaml](configs/cifar.yaml) and [clothing1m.yaml](configs/clothing1m.yaml). [train.py](train.py) sets the round budget for synthetic CIFAR-100 runs.

| Parameter | CIFAR-10 / 10N | CIFAR-100 | CIFAR-100N | Clothing1M |
| --- | ---: | ---: | ---: | ---: |
| Backbone | ResNet-18 | ResNet-18 | ResNet-18 | ResNet-50 |
| Clients per round / total | 10 / 20 | 10 / 20 | 10 / 20 | 10 / 20 |
| Dirichlet α | 0.5 | 0.5 | 0.5 | 0.5 |
| Communication rounds | 300 | 400 | 300 | 100 |
| Local epochs | 1 | 1 | 1 | 1 |
| Training batch size | 128 | 128 | 128 | 32 |
| SGD learning rate | 0.01 | 0.01 | 0.01 | 0.001 |
| EMA coefficient | 0.8 | 0.8 | 0.8 | 0.8 |
| First round for collecting votes | 60 | 60 | 60 | 20 |
| Earliest round for extra down-weighting | 80 | 80 | 80 | 30 |

With the default settings, strict confirmation requires at least two votes for the same alternative class in the last four client participations. A confirmed strict action halves the base weight while active. A short CIFAR run with `--rounds` below 80 can check the training pipeline, but it cannot exercise this additional down-weighting.
