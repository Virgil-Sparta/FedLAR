import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fedlar.config import load_yaml


def parse_config():
    parser = argparse.ArgumentParser(description="Train FedLAR")
    parser.add_argument("--dataset", choices=["cifar10", "cifar100", "clothing1m"], default="cifar10")
    parser.add_argument("--data-root", type=Path, default=os.getenv("FEDLAR_DATA_ROOT"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--noise", choices=["symmetric", "pairflip", "aggregate", "worst", "noisy"])
    parser.add_argument("--rate", type=float)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=int)
    device.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.gpu is not None:
        if args.gpu < 0:
            parser.error("--gpu must be non-negative")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    clothing = args.dataset == "clothing1m"
    cfg = load_yaml(ROOT / "configs" / ("clothing1m.yaml" if clothing else "cifar.yaml"))
    cfg["data"]["dataset"] = args.dataset
    cfg["data"]["root"] = str((args.data_root or ROOT / cfg["data"]["root"]).expanduser().resolve())
    cfg["output_root"] = str((args.out or ROOT / cfg["output_root"]).expanduser().resolve())
    cfg["runtime"]["require_cuda"] = not args.cpu
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.alpha is not None:
        cfg["partition"]["alpha"] = args.alpha

    if clothing:
        if args.download or args.noise or args.rate is not None:
            parser.error("Clothing1M requires local images and annotations")
        if args.weights:
            cfg["model"]["weights_path"] = str(args.weights.expanduser().resolve())
    else:
        if args.weights:
            parser.error("--weights is for Clothing1M")
        cfg["data"]["download"] = args.download
        human = {"aggregate": "aggre_label", "worst": "worse_label", "noisy": "noisy_label"}
        if args.noise in human:
            if (args.noise == "noisy") != (args.dataset == "cifar100") or args.rate is not None:
                parser.error("Use aggregate/worst for CIFAR-10N or noisy for CIFAR-100N, without --rate")
            cfg["noise"] = dict(type=args.dataset + "n", label_set=human[args.noise])
        else:
            if args.noise:
                cfg["noise"]["type"] = args.noise
            if args.rate is not None:
                cfg["noise"]["rate"] = args.rate
            if args.dataset == "cifar100":
                cfg["federation"]["rounds"] = 400
    if args.rounds is not None:
        cfg["federation"]["rounds"] = args.rounds
    return cfg


if __name__ == "__main__":
    config = parse_config()
    from fedlar.run import run_experiment

    run_experiment(config)
