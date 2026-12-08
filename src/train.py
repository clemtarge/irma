"""Train a selected configuration; select on validation, then test once."""

import argparse
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import ROOT, configuration
from .data import Records, Normalization, channel_weights, collate, data_folder, quantize
from .model import IRMA
from .mup.utils import optimizer_and_scheduler


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def classification_metrics(probabilities, targets):
    prevalence = float(targets.mean())
    auprc = float(average_precision_score(targets, probabilities))
    predicted = probabilities >= 0.5
    return dict(
        auroc=float(roc_auc_score(targets, probabilities)) if 0 < prevalence < 1 else float("nan"),
        auprc=auprc,
        nauprc=(auprc - prevalence) / (1 - prevalence) if prevalence < 1 else float("nan"),
        prevalence=prevalence,
        accuracy=float(accuracy_score(targets, predicted)),
        f1=float(f1_score(targets, predicted, zero_division=0)),
    )


def forecast_metrics(prediction, target, raw_prediction, raw_target):
    error = prediction.astype(np.float64) - target
    variance = np.square(target.astype(np.float64) - target.mean(dtype=np.float64)).sum()
    return dict(
        mse=float(np.square(error).mean()),
        mae=float(np.abs(error).mean()),
        r2=float(1 - np.square(error).sum() / variance) if variance > 0 else float("nan"),
        mape=float(
            np.mean(
                np.abs(raw_prediction.astype(np.float64) - raw_target)
                / np.maximum(np.abs(raw_target), np.finfo(np.float64).eps)
            )
        ),
    )


def training_loss(model, normalizer, batch, weights, mask_generator, backend):
    cfg = model.config
    dynamic = normalizer.standardize(batch.dynamic)
    if model.classification:
        hidden = (
            torch.rand(len(dynamic), generator=mask_generator, device=dynamic.device)
            < cfg["mask_rate"]
        ) & ~torch.isin(dynamic[:, 2], model.discrete_labels)
        targets = quantize(dynamic[hidden, 1], cfg["bins"])
        dynamic[hidden, 1] = 0.0
        logits, ssl_logits = model(
            dynamic,
            batch.sequence_id,
            batch.requests,
            batch.horizons,
            batch.groups,
            hidden,
            backend,
        )
        ce = F.cross_entropy(ssl_logits.float(), targets, reduction="none")
        ssl = (ce * weights[dynamic[hidden, 2].long()]).sum() / max(len(targets), 1)
        return F.binary_cross_entropy_with_logits(logits, batch.targets) + cfg["lambda_ce"] * ssl
    logits = model(
        dynamic,
        batch.sequence_id,
        batch.requests,
        batch.horizons,
        batch.groups,
        batch.hidden,
        backend,
    )
    targets = quantize(normalizer.standardize(batch.outputs)[:, 1], cfg["bins"])
    ce = F.cross_entropy(logits, targets, reduction="none") * weights[batch.outputs[:, 2].long()]
    requests = batch.output_requests
    forecast = ce[requests].sum() / requests.sum().clamp_min(1)
    ssl = ce[~requests].sum() / (~requests).sum().clamp_min(1)
    return forecast + cfg["lambda_ce"] * ssl


@torch.no_grad()
def evaluate(model, normalizer, loader, device, backend):
    """Unmasked FP32 evaluation; forecast metrics pool all requested values."""
    model.eval()
    predictions, targets, raw_predictions, raw_targets, ids = [], [], [], [], []
    loss_sum, count = 0.0, 0
    for cpu_batch in loader:
        batch = cpu_batch.to(device)
        dynamic = normalizer.standardize(batch.dynamic)
        output = model(
            dynamic,
            batch.sequence_id,
            batch.requests,
            batch.horizons,
            batch.groups,
            batch.hidden,
            backend,
        )
        ids.extend(str(x) for x in batch.record_ids)
        if model.classification:
            logits, _ = output
            loss_sum += F.binary_cross_entropy_with_logits(
                logits, batch.targets, reduction="sum"
            ).item()
            count += len(logits)
            predictions.append(logits.sigmoid().cpu().numpy())
            targets.append(batch.targets.cpu().numpy())
        else:
            labels = batch.outputs[:, 2].long()
            target_bins = quantize(
                normalizer.standardize(batch.outputs)[:, 1], model.config["bins"]
            )
            loss_sum += F.cross_entropy(output.float(), target_bins, reduction="sum").item()
            count += len(output)
            predicted = normalizer.decode(output.float(), labels)
            true = batch.outputs[:, 1]
            predictions.append(normalizer.metric_scale(predicted, labels).cpu().numpy())
            targets.append(normalizer.metric_scale(true, labels).cpu().numpy())
            raw_predictions.append(predicted.cpu().numpy())
            raw_targets.append(true.cpu().numpy())
    payload = dict(
        prediction=np.concatenate(predictions),
        target=np.concatenate(targets),
        record_ids=np.asarray(ids, dtype=str),
    )
    if model.classification:
        metrics = classification_metrics(payload["prediction"], payload["target"])
    else:
        payload.update(
            raw_prediction=np.concatenate(raw_predictions), raw_target=np.concatenate(raw_targets)
        )
        metrics = forecast_metrics(
            payload["prediction"],
            payload["target"],
            payload["raw_prediction"],
            payload["raw_target"],
        )
    metrics["loss"] = loss_sum / max(count, 1)
    return metrics, payload


def run(args):
    cfg = configuration(args.dataset, args.task, args.size)
    cfg.update(seed=args.seed, workers=args.workers, epochs=args.epochs, patience=5)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Install a CUDA-enabled PyTorch build and select an available GPU."
            )
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("The main recipes require BF16-capable CUDA (Ampere or newer).")
    backend = "flex" if device.type == "cuda" else "sdpa"
    folder = data_folder(args.data_root, cfg)
    output = (
        Path(args.output)
        if args.output
        else ROOT / "outputs" / args.task / args.dataset / args.size / f"seed{args.seed}"
    )
    if (output / "result.json").exists() or (output / "history.csv").exists():
        raise FileExistsError(
            f"{output} contains a run already. Use --output to choose a new directory."
        )
    seed_everything(args.seed)
    datasets = {split: Records(folder, split, cfg) for split in ("train", "val", "test")}
    model = IRMA(cfg, datasets["train"].vocabulary).to(device)
    inference_parameters = sum(p.numel() for p in model.parameters())
    if model.classification:
        # The masked-value vector is only used for training, not classification inference.
        inference_parameters -= model.embedding_value_mask.numel()
        model.add_ssl_head(device)
    normalizer = Normalization(folder, datasets["train"].vocabulary, device, args.dataset)
    weights = channel_weights(datasets["train"]).to(device)
    loaders = {}
    for split, offset in (("train", 0), ("val", 100000), ("test", 200000)):
        loaders[split] = DataLoader(
            datasets[split],
            batch_size=cfg["batch_size"],
            shuffle=split == "train",
            collate_fn=collate,
            num_workers=cfg["workers"],
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(args.seed + offset),
        )
    steps = math.ceil(len(loaders["train"]) / cfg["accumulation_steps"])
    optimizer, scheduler = optimizer_and_scheduler(model, steps)
    mask_generator = torch.Generator(device=device).manual_seed(args.seed + 200000)
    output.mkdir(parents=True, exist_ok=True)
    cfg.update(
        device=str(device),
        backend=backend,
        data_folder=str(folder.resolve()),
        torch_version=torch.__version__,
        numpy_version=np.__version__,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    )
    (output / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    criterion = "auroc" if model.classification else "mse"
    reported_metrics = ("auroc", "auprc") if model.classification else ("mse", "mae", "r2")
    best = -math.inf if model.classification else math.inf
    best_state, best_epoch, stale, history = None, 0, 0, []
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        records_in_step, total_records, total_loss = 0, 0, 0.0
        for step, cpu_batch in enumerate(
            tqdm(loaders["train"], desc=f"Epoch {epoch}", leave=False)
        ):
            batch = cpu_batch.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = training_loss(model, normalizer, batch, weights, mask_generator, backend)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            n = len(batch.record_ids)
            (loss * n).backward()
            records_in_step += n
            total_records += n
            total_loss += loss.item() * n
            if (step + 1) % cfg["accumulation_steps"] == 0 or step + 1 == len(loaders["train"]):
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.div_(records_in_step)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                records_in_step = 0
        validation, _ = evaluate(model, normalizer, loaders["val"], device, backend)
        value = validation[criterion]
        if not math.isfinite(value):
            raise FloatingPointError(f"Undefined validation {criterion}; check data and classes")
        history.append(
            dict(
                epoch=epoch,
                train_loss=total_loss / total_records,
                **{f"val_{k}": v for k, v in validation.items()},
            )
        )
        validation_text = ", ".join(
            f"val {metric}={validation[metric]:.6f}" for metric in reported_metrics
        )
        print(f"Epoch {epoch}: loss={history[-1]['train_loss']:.5f}, {validation_text}", flush=True)
        improved = value > best if model.classification else value < best
        if improved:
            best, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, output / "best.pt")
        else:
            stale += 1
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if stale >= cfg["patience"]:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    model.load_state_dict(best_state)
    selected = {
        k.removeprefix("val_"): v
        for k, v in history[best_epoch - 1].items()
        if k.startswith("val_")
    }
    test, test_predictions = evaluate(model, normalizer, loaders["test"], device, backend)
    # These files are local, ignored by Git, and may contain confidential predictions.
    np.savez_compressed(output / "test_predictions.npz", **test_predictions)
    result = dict(
        dataset=args.dataset,
        task=args.task,
        size=args.size,
        seed=args.seed,
        best_epoch=best_epoch,
        epochs=len(history),
        parameters=sum(p.numel() for p in model.parameters()),
        inference_parameters=inference_parameters,
        training_seconds=seconds,
        seconds_per_epoch=seconds / len(history),
        validation=selected,
        test=test,
    )
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Saved {output}")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["mimic3", "physionet", "ushcn", "activity"], required=True)
    p.add_argument("--task", choices=["forecast", "mortality", "los_gt3"], default="forecast")
    p.add_argument("--size", choices=["small", "big"], default="big")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--members", type=int, default=1, help="Independently trained models to average")
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=500)
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be positive")
    if args.members < 1:
        raise SystemExit("--members must be positive")
    if args.members == 1:
        run(args)
    else:
        from .launch import run_ensemble

        run_ensemble(args)
