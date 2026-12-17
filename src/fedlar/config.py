from pathlib import Path

import yaml


def load_yaml(path):
    with Path(path).open(encoding="utf8") as f:
        return yaml.safe_load(f)


def validate_experiment(cfg):
    f = cfg["federation"]
    p = cfg["partition"]
    if p["num_clients"] < 1 or p["alpha"] <= 0 or not 0 < f["participation_rate"] <= 1:
        raise ValueError("Invalid client partition or participation rate")
    if min(f["rounds"], f["train_batch_size"], f["measure_batch_size"], f["local_epochs"],
           cfg["evaluation"]["every_rounds"], cfg["optimizer"]["persistence_checkpoint_interval_rounds"]) < 1:
        raise ValueError("Round counts, intervals and batch sizes must be positive")
    tracking = cfg["tracker"]
    if not 0 <= tracking["ema_beta"] < 1 or tracking["warmup_participations"] < 0:
        raise ValueError("Invalid EMA configuration")
    hc = cfg["hc_lar"]
    if not 1 <= hc["persistence_required"] <= hc["history_window"] <= hc["minimum_participations"]:
        raise ValueError("Invalid history length")
    if not 0 <= hc["trusted_ema_rank"] <= 1:
        raise ValueError("Invalid context selection threshold")
