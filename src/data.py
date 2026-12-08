"""Direct observation records, packed batches and benchmark normalization."""

from dataclasses import dataclass, fields
import copy
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class Batch:
    record_ids: list
    dynamic: torch.Tensor  # [tokens, 3]: time, raw value, channel ID
    sequence_id: torch.Tensor  # [tokens]: prevents attention across records
    requests: torch.Tensor
    horizons: torch.Tensor
    groups: torch.Tensor  # equal for simultaneous observations
    hidden: torch.Tensor
    outputs: torch.Tensor  # forecast/SSL targets; never model inputs
    output_requests: torch.Tensor
    targets: torch.Tensor  # one binary label per record (classification)

    def to(self, device):
        return Batch(
            **{
                f.name: (
                    getattr(self, f.name).to(device)
                    if isinstance(getattr(self, f.name), torch.Tensor)
                    else getattr(self, f.name)
                )
                for f in fields(self)
            }
        )


def data_folder(root, config):
    root = Path(root)
    if config["task"] == "forecast":
        return root / "processed_forecasting" / config["dataset"]
    return root / "processed_classification" / config["task"] / config["dataset"]


def load_metadata(folder):
    for name in ("records.pkl", "vocabulary.json", "stats.csv"):
        if not (folder / name).is_file():
            raise FileNotFoundError(
                f"Missing {folder / name}. Run the corresponding preprocessing notebook; see preprocessing/README.md."
            )
    return json.loads((folder / "vocabulary.json").read_text())


class Records(Dataset):
    def __init__(self, folder, split, config):
        self.vocabulary = load_metadata(Path(folder))
        # Only load locally prepared/trusted pickle files.
        with (Path(folder) / "records.pkl").open("rb") as handle:
            self.records = pickle.load(handle)[split]
        self.ids = list(self.records)
        self.config = config
        self.classification = config["task"] != "forecast"
        self.mask_rate = config["mask_rate"] if split == "train" else 0.0
        self.discrete = torch.tensor(
            [self.vocabulary["label"][k] for k in self.vocabulary["discrete_dynamic_labels"]]
        )

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        rid = self.ids[index]
        record = self.records[rid]
        dynamic = torch.from_numpy(record["dynamic"])
        if self.classification:
            dynamic = dynamic[(dynamic[:, 0] >= 0) & (dynamic[:, 0] <= 2880)]
            dynamic = dynamic[torch.argsort(dynamic[:, 0], stable=True)]
            if not len(dynamic):
                raise ValueError(
                    "A classification record has no observations in the first 48 hours"
                )
            _, groups = torch.unique_consecutive(dynamic[:, 0], return_inverse=True)
            requests = hidden = torch.zeros(len(dynamic), dtype=torch.bool)
            return dict(
                record_id=rid,
                dynamic=dynamic,
                requests=requests,
                horizons=torch.zeros(len(dynamic)),
                groups=groups,
                hidden=hidden,
                outputs=torch.empty(0, 3),
                output_requests=torch.empty(0, dtype=torch.bool),
                target=torch.tensor(record["target"], dtype=torch.float32),
            )
        time, value, channel = dynamic.unbind(dim=1)
        origin = self.config["origin"]
        requests = (time >= origin) & ~torch.isin(channel, self.discrete)
        horizons = torch.where(requests, time - origin, torch.zeros_like(time))
        time = torch.where(requests, torch.full_like(time, origin), time)
        order = torch.argsort(time, stable=True)
        time, value, channel = time[order], value[order], channel[order]
        requests, horizons = requests[order], horizons[order]
        request_positions = torch.nonzero(requests, as_tuple=False)
        end = len(time) if not len(request_positions) else int(request_positions[-1, 0]) + 1
        time, value, channel = time[:end], value[:end], channel[:end]
        requests, horizons = requests[:end], horizons[:end]
        hidden = requests.clone()
        if self.mask_rate > 0:
            eligible = ~requests & ~torch.isin(channel, self.discrete)
            hidden |= eligible & (torch.rand(len(time)) < self.mask_rate)
        output = torch.stack([time, value, channel], dim=1)
        dynamic = output.clone()
        dynamic[hidden, 1] = 0.0
        _, counts = torch.unique(time, return_counts=True)
        groups = torch.repeat_interleave(torch.arange(len(counts)), counts)
        return dict(
            record_id=rid,
            dynamic=dynamic,
            requests=requests,
            horizons=horizons,
            groups=groups,
            hidden=hidden,
            outputs=output[hidden],
            output_requests=requests[hidden],
            target=torch.tensor(float("nan")),
        )


def collate(samples):
    def cat(key):
        return torch.cat([s[key] for s in samples])

    return Batch(
        [s["record_id"] for s in samples],
        cat("dynamic"),
        torch.cat(
            [torch.full((len(s["dynamic"]),), i, dtype=torch.long) for i, s in enumerate(samples)]
        ),
        cat("requests"),
        cat("horizons"),
        cat("groups"),
        cat("hidden"),
        cat("outputs"),
        cat("output_requests"),
        torch.stack([s["target"] for s in samples]),
    )


class Normalization:
    """Shared train+validation stats; safe input division, raw-std decoding."""

    def __init__(self, folder, vocabulary, device, dataset):
        frame = pd.read_csv(Path(folder) / "stats.csv")
        self.dataset = dataset
        size = max(vocabulary["label"].values()) + 1
        self.lookup = torch.zeros(size, dtype=torch.long, device=device)
        self.lookup[torch.tensor(frame.label_map.to_numpy(), device=device)] = torch.arange(
            len(frame), device=device
        )
        self.mean, self.std, self.minimum, self.maximum = [
            torch.tensor(frame[name].to_numpy(), dtype=torch.float32, device=device)
            for name in ("mean", "std", "min", "max")
        ]
        self.discrete = torch.tensor(
            [vocabulary["label"][k] for k in vocabulary["discrete_dynamic_labels"]], device=device
        )

    def standardize(self, dynamic):
        result = dynamic.clone()
        idx = self.lookup[dynamic[:, 2].long()]
        std = self.std[idx]
        scale = torch.where(torch.isfinite(std) & (std > 0), std + 1e-6, 1.0)
        values = (dynamic[:, 1] - self.mean[idx]) / scale
        result[:, 1] = torch.where(
            torch.isin(dynamic[:, 2], self.discrete), dynamic[:, 1].int(), values
        )
        return result

    def decode(self, logits, channels):
        edges = torch.linspace(-5.0, 5.0, logits.shape[-1] + 1, device=logits.device)
        centers = (edges[:-1] + edges[1:]) / 2
        z = (logits.softmax(-1) * centers).sum(-1)
        idx = self.lookup[channels.long()]
        std = self.std[idx]
        std = torch.where(torch.isfinite(std) & (std >= 0), std, 1.0)
        return self.mean[idx] + std * z

    def metric_scale(self, values, channels):
        if self.dataset == "ushcn":
            return values
        idx = self.lookup[channels.long()]
        span = self.maximum[idx] - self.minimum[idx]
        return torch.where(span != 0, (values - self.minimum[idx]) / (span + 1e-6), values)


def channel_weights(dataset):
    """Inverse training-frequency weights; forecast counts include expected SSL masks."""
    data = copy.copy(dataset)
    data.mask_rate = 0.0
    size = max(data.vocabulary["label"].values()) + 1
    history = torch.zeros(size, dtype=torch.float64)
    future = torch.zeros_like(history)
    for sample in data:
        labels = sample["dynamic"][:, 2].long()
        continuous = ~torch.isin(labels, data.discrete)
        history += torch.bincount(labels[continuous & ~sample["requests"]], minlength=size)
        future += torch.bincount(labels[sample["requests"]], minlength=size)
    counts = history if data.classification else future + dataset.mask_rate * history
    active = counts > 0
    if not active.any():
        raise ValueError("No continuous training values")
    weights = torch.zeros(size)
    weights[active] = (counts.sum() / (active.sum() * counts[active])).float()
    return weights


def quantize(values, bins):
    edges = torch.linspace(-5.0, 5.0, bins + 1, device=values.device)
    return (torch.bucketize(values.contiguous(), edges) - 1).clamp(0, bins - 1)
