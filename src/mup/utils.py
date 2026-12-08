"""muP initialization and AdamW scaling at base width 32."""

import torch
from ..components import LinearWarmupInvSqrt

BASE = 32  # muP reference width for transferring the selected optimizer settings.
BASE_FFN = int(4 * BASE * 2 / 3)


def initialize(model):
    width = model.config["width"]
    for name, parameter in model.named_parameters():
        if name.endswith(".rope_log_beta") or "x_q.weight" in name or "final_ffn.weight" in name:
            # muP: zero query/readout weights; zero log-beta separately starts RoPE unscaled.
            torch.nn.init.zeros_(parameter)
        elif "embedding" in name:
            # muP: keep learned embedding variance independent of model width.
            torch.nn.init.normal_(parameter, std=1.0)
        elif "feed_forward.w2.weight" in name:
            # muP: scale by FFN fan-in, retaining the selected sqrt(2) gain.
            torch.nn.init.normal_(parameter, std=2**0.5 / parameter.shape[1] ** 0.5)
        elif any(
            part in name
            for part in (
                "x_kv.weight",
                "xo.weight",
                "feed_forward.w1.weight",
                "feed_forward.w3.weight",
            )
        ):
            # muP: hidden matrix initialization scales as 1/sqrt(fan-in).
            torch.nn.init.normal_(parameter, std=width**-0.5)


def optimizer_and_scheduler(model, steps_per_epoch):
    initialize(model)
    cfg = model.config
    groups = [[] for _ in range(5)]  # input/norm, output, hidden D, hidden FFN, RoPE
    for name, parameter in model.named_parameters():
        if name.endswith(".rope_log_beta"):
            group = 4
        elif "embedding" in name or "norm" in name or "bias" in name:
            group = 0
        elif "final_ffn.weight" in name:
            group = 1
        elif "feed_forward.w2.weight" in name:
            group = 3
        else:
            group = 2
        groups[group].append(parameter)
    settings = [
        dict(params=group, lr=cfg["lr"], weight_decay=cfg["weight_decay"]) for group in groups
    ]
    settings[4]["weight_decay"] = 0.0
    optimizer = torch.optim.AdamW(settings)
    # muP: input, output and norm groups retain their selected base learning rate.
    for index, ratio in ((2, cfg["width"] / BASE), (3, int(4 * cfg["width"] * 2 / 3) / BASE_FFN)):
        # muP: hidden-matrix AdamW learning rates shrink with the fan-in width ratio.
        optimizer.param_groups[index]["lr"] /= ratio
        # Preserve AdamW's lr * weight_decay shrinkage after rescaling the learning rate.
        optimizer.param_groups[index]["weight_decay"] *= ratio
    # Apply the same scheduler multiplier to every group, preserving muP learning-rate ratios.
    if cfg["scheduler"] == "constant":
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    else:
        scheduler = LinearWarmupInvSqrt(optimizer, round(cfg["warmup_epochs"] * steps_per_epoch))
    return optimizer, scheduler
