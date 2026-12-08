"""Run the selected recipes, one process per GPU, and summarize seed means."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .config import ROOT, configuration
from .data import data_folder, load_metadata
from .train import classification_metrics, forecast_metrics

TASKS = [("forecast", d) for d in ("mimic3", "physionet", "ushcn", "activity")] + [
    ("mortality", "mimic3"),
    ("mortality", "physionet"),
    ("los_gt3", "physionet"),
]


def combine(paths, task, destination):
    """Average forecast values or classification probabilities, never logits."""
    first = None
    for index, path in enumerate(paths):
        with np.load(path / "test_predictions.npz", allow_pickle=False) as saved:
            current = dict(saved)
        if first is None:
            first = current
            mean = current["prediction"].astype(np.float64)
            raw_mean = current.get("raw_prediction", mean).astype(np.float64)
        else:
            np.testing.assert_array_equal(current["target"], first["target"])
            np.testing.assert_array_equal(current["record_ids"], first["record_ids"])
            mean += current["prediction"]
            raw_mean += current.get("raw_prediction", current["prediction"])
    mean /= len(paths)
    raw_mean /= len(paths)
    metrics = (
        forecast_metrics(mean, first["target"], raw_mean, first["raw_target"])
        if task == "forecast"
        else classification_metrics(mean, first["target"])
    )
    members = [json.loads((p / "result.json").read_text()) for p in paths]
    result = dict(
        members=len(paths),
        test=metrics,
        parameters=sum(r["parameters"] for r in members),
        training_seconds=sum(r["training_seconds"] for r in members),
    )
    (destination / "ensemble.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_ensemble(args):
    """Train members sequentially on one GPU, save them, then average predictions."""
    from .train import run

    destination = (
        args.output
        if args.output is not None
        else ROOT / "outputs" / args.task / args.dataset / args.size
        / f"ensemble{args.members}-seed{args.seed}"
    )
    paths = [destination / f"member{member:02d}" for member in range(args.members)]
    if any(path.exists() and any(path.iterdir()) for path in paths):
        raise FileExistsError(f"An ensemble member already exists in {destination}; choose --output.")
    for member, path in enumerate(paths):
        member_args = argparse.Namespace(**vars(args))
        member_args.seed = args.seed + 1000000 * member
        member_args.members = 1
        member_args.output = path
        print(f"Ensemble member {member + 1}/{args.members}", flush=True)
        run(member_args)
    result = combine(paths, args.task, destination)
    print(json.dumps(result, indent=2))
    print(f"Saved ensemble metrics to {destination / 'ensemble.json'}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["forecast", "classification"], required=True)
    p.add_argument("--sizes", nargs="+", choices=["small", "big"], default=["big"])
    p.add_argument("--datasets", nargs="+", choices=["mimic3", "physionet", "ushcn", "activity"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--members", type=int, choices=[1, 10], default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--output-root", type=Path, default=ROOT / "outputs")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    gpus = os.environ.get("GPU_IDS", "0").split()
    if not gpus or len(set(gpus)) != len(gpus):
        p.error("GPU_IDS must be nonempty with no duplicates")
    if not all(gpu.isdigit() or gpu == "cpu" for gpu in gpus):
        p.error("GPU_IDS must contain integer indices (or cpu for debugging)")
    tasks = [
        (t, d)
        for t, d in TASKS
        if (t == "forecast") == (args.task == "forecast")
        and (args.datasets is None or d in args.datasets)
    ]
    if not tasks:
        p.error("No valid task/dataset combination")
    jobs, groups = [], []
    for task, dataset in tasks:
        for size in args.sizes:
            if not args.dry_run:
                load_metadata(data_folder(args.data_root, configuration(dataset, task, size)))
            for seed in args.seeds:
                destination = args.output_root / task / dataset / size / f"seed{seed}"
                if args.members > 1:
                    destination = destination.with_name(f"ensemble10-seed{seed}")
                paths = []
                for member in range(args.members):
                    path = destination / f"member{member:02d}" if args.members > 1 else destination
                    if not args.dry_run and path.exists() and any(path.iterdir()):
                        raise FileExistsError(
                            f"Run directory already exists: {path}. Choose --output-root for a new run."
                        )
                    paths.append(path)
                    jobs.append(
                        [
                            sys.executable,
                            "-m",
                            "src.train",
                            "--task",
                            task,
                            "--dataset",
                            dataset,
                            "--size",
                            size,
                            "--seed",
                            str(seed + 1000000 * member),
                            "--workers",
                            str(args.workers),
                            "--data-root",
                            str(args.data_root.resolve()),
                            "--output",
                            str(path.resolve()),
                        ]
                    )
                groups.append((task, dataset, size, seed, destination, paths))

    def worker(slot):
        gpu = gpus[slot]
        for command in jobs[slot :: len(gpus)]:
            env = dict(
                os.environ,
                OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
                TORCHINDUCTOR_COMPILE_THREADS="1",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
            )
            env["CUDA_VISIBLE_DEVICES"] = "" if gpu == "cpu" else gpu
            command = command + ["--device", "cpu" if gpu == "cpu" else "cuda:0"]
            if args.dry_run:
                print(f"GPU {gpu}: " + " ".join(command), flush=True)
            else:
                subprocess.run(command, cwd=ROOT, env=env, check=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, range(len(gpus))))
    if args.dry_run:
        print(f"{len(jobs)} runs; one job per GPU. No files were changed.")
        return
    rows = []
    for task, dataset, size, seed, destination, paths in groups:
        result = (
            combine(paths, task, destination)
            if args.members > 1
            else json.loads((paths[0] / "result.json").read_text())
        )
        rows.append(
            dict(
                task=task,
                dataset=dataset,
                size=size,
                seed=seed,
                members=args.members,
                **result["test"],
                parameters=result["parameters"],
                training_seconds=result["training_seconds"],
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_root / f"{args.task}_{args.members}models_seeds.csv", index=False)
    metrics = ["mse", "mae"] if args.task == "forecast" else ["auroc", "auprc", "nauprc"]
    summary = frame.groupby(["task", "dataset", "size"])[metrics].agg(["mean", "std"])
    summary.to_csv(args.output_root / f"{args.task}_{args.members}models_summary.csv")
    print(summary.to_string())
    means = frame.groupby(["size", "task", "dataset"])[metrics].mean()
    if args.task == "forecast":
        overall = np.exp(np.log(means).groupby("size").mean())
    else:
        overall = means[["auroc", "nauprc"]].groupby("size").mean()
    print("Across the selected datasets/tasks:\n" + overall.to_string())


if __name__ == "__main__":
    main()
