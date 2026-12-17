from __future__ import annotations

import copy
import hashlib
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import yaml

from .config import validate_experiment
from .data import build_federated_data, image_transforms, client_dataset, test_dataset
from .federated import (
    cpu_state_dict,
    evaluate_model,
    make_loader,
    measure_model,
    train_local,
    train_two_fold_context_probes,
    aggregate_models,
)
from .hc_lar import build_hc_lar_plan, commit_hc_lar_history, trusted_context_mask
from .hc_lar_training import build_hc_lar_training_action, commit_hc_lar_drop_bank
from .models import build_model, initialize_pretrained_backbone
from .reweighting import build_training_weight_plan
from .tracker import SampleTracker
from .utils import (
    atomic_write_json,
    config_hash,
    read_json,
    run_id_from_config,
    seed_everything,
    stable_seed,
)


class Federation:
    def __init__(self, cfg, data, device):
        self.cfg = cfg
        self.data = data
        self.fed = cfg["federation"]
        self.device = device
        self.amp = device.type == "cuda" and cfg["runtime"]["amp"]
        self.channels_last = device.type == "cuda" and cfg["runtime"]["channels_last"]
        self.workers = cfg["runtime"]["num_workers"]
        self.factory = partial(build_model, cfg["model"]["name"], data.num_classes)
        self.tracker = SampleTracker(**cfg["tracker"])
        self.train_transform, self.measure_transform = image_transforms(cfg["data"]["dataset"])
        self.test_loader = make_loader(
            test_dataset(data, self.measure_transform), self.fed["measure_batch_size"],
            False, self.workers, stable_seed(cfg["seed"], "test"), device.type == "cuda",
        )
        seed_everything(cfg["seed"])
        self.model = self.new_model()

    def new_model(self):
        model = self.factory().to(self.device)
        if self.channels_last:
            model = model.to(memory_format=torch.channels_last)
        return model

    def context(self, client, index, global_state, train, measure, pre, base):
        hc = self.cfg["hc_lar"].copy()
        mask = trusted_context_mask(base, maximum_ema_rank=hc.pop("trusted_ema_rank"))
        devices = [torch.cuda.current_device()] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            probe = train_two_fold_context_probes(
                model_factory=self.factory, global_state=global_state,
                train_dataset=train, measure_dataset=measure, device=self.device,
                optimizer_config=self.cfg["optimizer"],
                train_batch_size=self.fed["train_batch_size"],
                measure_batch_size=self.fed["measure_batch_size"],
                num_workers=self.workers, seed=stable_seed(self.cfg["seed"], "context-fold", client),
                amp=self.amp, channels_last=self.channels_last, context_sample_mask=mask,
                balance_context_classes=hc.pop("balance_context_classes"),
                minimum_context_samples=hc.pop("minimum_context_samples"),
                fallback_to_all_context=True, num_classes=self.data.num_classes,
            )
        measured = probe.measurement
        if not np.array_equal(pre.sample_ids, measured.sample_ids):
            raise ValueError("Probe and target samples are not aligned")
        plan = build_hc_lar_plan(
            self.tracker.states, sample_ids=pre.sample_ids, observed_labels=pre.labels,
            pre_probabilities=pre.probabilities, pre_logits=pre.logits,
            context_logits=measured.logits, context_self_excluded=probe.self_excluded,
            context_trusted=probe.trusted_context, context_class_counts=probe.context_class_counts,
            ema_ranks=base.ema_ranks, ema_beta=self.tracker.ema_beta, **hc,
        )
        action = build_hc_lar_training_action(
            plan, base_weights=base.weights, observed_labels=pre.labels,
            states=self.tracker.states, num_classes=self.data.num_classes,
            round_index=index,
            **self.cfg["hc_lar_training"],
        )
        return plan, action

    def client_step(self, client, index, global_state):
        seed = stable_seed(self.cfg["seed"], "client", index, client)
        seed_everything(seed)
        train = client_dataset(self.data, client, self.train_transform)
        measure = client_dataset(self.data, client, self.measure_transform)
        loader_args = (self.workers, seed, self.device.type == "cuda")
        batches = make_loader(train, self.fed["train_batch_size"], True, *loader_args)
        evaluation = make_loader(measure, self.fed["measure_batch_size"], False, *loader_args)
        model = self.new_model()
        model.load_state_dict(global_state)
        pre = measure_model(model, evaluation, self.device, self.channels_last)
        base = build_training_weight_plan(
            self.tracker.states, pre.sample_ids, observed_labels=pre.labels,
            warmup_participations=self.tracker.warmup, **self.cfg["training_reweighting"],
        )
        plan, action = self.context(client, index, global_state, train, measure, pre, base)
        loss = train_local(
            model, batches, self.device, self.fed["local_epochs"], self.cfg["optimizer"],
            self.amp, self.channels_last, sample_weights=action.observed_weight_mapping(),
        )
        self.tracker.update(pre)
        commit_hc_lar_history(self.tracker.states, plan)
        commit_hc_lar_drop_bank(self.tracker.states, action)
        return cpu_state_dict(model), len(train), loss

    def round(self, index, folder):
        start = time.monotonic()
        rng = np.random.default_rng(stable_seed(self.cfg["seed"], "selection", index))
        n = len(self.data.client_indices)
        count = max(1, int(round(n * self.fed["participation_rate"])))
        clients = np.sort(rng.choice(n, size=count, replace=False)).tolist()
        global_state = cpu_state_dict(self.model)
        models, sizes, losses = [], [], []
        for client in clients:
            state, size, loss = self.client_step(client, index, global_state)
            models.append(state)
            sizes.append(size)
            losses.append(loss)
        self.model.load_state_dict(aggregate_models(models, sizes))
        result = dict(
            run_id=folder.name, round=index, selected_clients=clients,
            mean_train_loss=float(np.mean(losses)),
        )
        if (index + 1) % self.cfg["evaluation"]["every_rounds"] == 0 or index + 1 == self.fed["rounds"]:
            result.update(evaluate_model(self.model, self.test_loader, self.device, self.channels_last))
        result["duration_seconds"] = time.monotonic() - start
        atomic_write_json(result, folder / "round_metrics" / f"round_{index:05d}.json")
        return result

    def save(self, path, index):
        tmp = path.with_suffix(".pt.tmp")
        torch.save(dict(
            config_hash=config_hash(self.cfg), round_completed=index,
            model_state=cpu_state_dict(self.model), tracker=self.tracker.state_dict(),
        ), tmp)
        tmp.replace(path)

    def restore(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["config_hash"] != config_hash(self.cfg):
            raise ValueError("Checkpoint and configuration differ")
        self.model.load_state_dict(checkpoint["model_state"])
        self.tracker.load_state_dict(checkpoint["tracker"])
        return checkpoint["round_completed"] + 1


def run_experiment(config):
    cfg = copy.deepcopy(config)
    validate_experiment(cfg)
    if cfg["runtime"]["require_cuda"] and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --cpu to run on CPU.")
    device = torch.device("cuda" if cfg["runtime"]["require_cuda"] else "cpu")
    data = build_federated_data(cfg)
    if cfg["data"]["dataset"] == "clothing1m":
        cfg["data"]["fingerprint"] = data.metadata["fingerprint"]
        weights = cfg["model"].get("weights_path")
        if weights:
            cfg["model"]["weights_sha256"] = hashlib.sha256(Path(weights).read_bytes()).hexdigest()

    folder = Path(cfg["output_root"]) / run_id_from_config(cfg)
    folder.mkdir(parents=True, exist_ok=True)
    summary = folder / "summary.json"
    if cfg["resume"] and read_json(summary, {}).get("status") == "complete":
        print(f"Already complete: {folder}")
        return folder
    print(f"Output: {folder} ({device})", flush=True)
    with (folder / "config.resolved.yaml").open("w", encoding="utf8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    if data.metadata:
        atomic_write_json(data.metadata, folder / "data_protocol.json")
    federation = Federation(cfg, data, device)
    checkpoint = folder / "checkpoint.pt"
    start = 0
    if cfg["resume"] and checkpoint.exists():
        start = federation.restore(checkpoint)
    elif cfg["model"].get("pretrained"):
        init = initialize_pretrained_backbone(federation.model, cfg["model"])
        atomic_write_json(init, folder / "initialization.json")
    rounds = cfg["federation"]["rounds"]
    interval = cfg["optimizer"]["persistence_checkpoint_interval_rounds"]
    for index in range(start, rounds):
        result = federation.round(index, folder)
        if (index + 1) % interval == 0 or index + 1 == rounds:
            federation.save(checkpoint, index)
        score = f" acc={100 * result['accuracy']:.2f}%" if "accuracy" in result else ""
        print(f"Round {index + 1}/{rounds} loss={result['mean_train_loss']:.4f}"
              f"{score} time={result['duration_seconds']:.1f}s", flush=True)
    final = read_json(folder / "round_metrics" / f"round_{rounds - 1:05d}.json")
    atomic_write_json(dict(
        status="complete", run_id=folder.name, rounds=rounds, final_metrics=final,
    ), summary)
    return folder
