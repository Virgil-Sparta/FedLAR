# FedLAR

Federated learning with noisy labels. FedLAR combines class-wise historical loss ranks with two-fold context probes. A client's confirmed evidence changes sample weights at later participations without changing the labels.

## Setup

Use Python 3.10 with matching PyTorch and torchvision builds for your GPU.

```bash
python -m pip install -r requirements.txt
```

## Training

```bash
python train.py --dataset cifar10 --download --gpu 1
python train.py --dataset cifar100 --noise pairflip --rate 0.4 --alpha 0.5 --seed 1 --gpu 1
python train.py --dataset cifar10 --noise worst --gpu 1
python train.py --dataset clothing1m --data-root data/clothing1m --gpu 1
```

CIFAR defaults to 40% symmetric noise, 20 clients and 50% participation. Use `--data-root` for existing datasets or `--download` for standard CIFAR images. For CIFAR-10N (`aggregate`, `worst`) and CIFAR-100N (`noisy`), place trusted annotations at `cifar10/CIFAR-10_human.pt` and `cifar100/CIFAR-100_human.pt` under the data root.

Clothing1M uses a fixed 64K training subset. Its root must contain `images/`, `noisy_train_key_list.txt`, `clean_test_key_list.txt`, `noisy_label_kv.txt` and `clean_label_kv.txt`. Pass `--weights resnet50-0676ba61.pth` for offline initialization.

Omit `--gpu` to use the visible GPU, or use `--cpu`. Edit `configs/` for other settings. Checkpoints, per-round metrics and final accuracy are saved under `outputs/`. Repeat the same command to resume.
