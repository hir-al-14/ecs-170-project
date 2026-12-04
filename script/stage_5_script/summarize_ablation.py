"""Collect the ablation results into a table and figures for the report."""
import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/stage5-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def summarize_group(dataset, variant, runs, baselines):
    row = {"dataset": dataset, "variant": variant, "n": len(runs)}
    for metric in ["accuracy", "macro_f1"]:
        values = [run["metrics"][metric] for run in runs]
        row[metric + "_mean"] = float(np.mean(values))
        row[metric + "_std"] = (
            float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        )

        # Compare each run with the baseline that used the same split and seed.
        differences = []
        for run in runs:
            seed = run["config"]["split_seed"]
            if seed in baselines:
                differences.append(
                    run["metrics"][metric] - baselines[seed]["metrics"][metric]
                )
        row[metric + "_paired_delta"] = (
            float(np.mean(differences)) if differences else None
        )
    return row


def plot_confusion(run, output):
    matrix = np.asarray(run["confusion_matrix"], dtype=float)
    matrix /= matrix.sum(axis=1, keepdims=True)
    dataset = run["config"]["dataset"]
    fig, ax = plt.subplots()
    image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set(
        xlabel="Predicted class index",
        ylabel="True class index",
        title=f"{dataset} baseline, seed 42",
    )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output / f"{dataset}_confusion.png")
    plt.close(fig)


def plot_curves(dataset, runs, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for run in runs:
        if run["config"]["split_seed"] != 42:
            continue
        history = run["history"]
        epochs = [entry["epoch"] for entry in history]
        variant = run["config"]["variant"]
        axes[0].plot(epochs, [entry["val_loss"] for entry in history], label=variant)
        axes[1].plot(epochs, [entry["train_loss"] for entry in history], label=variant)
        if variant == "baseline":
            plot_confusion(run, output)

    for ax, title in zip(axes, ["Validation loss", "Training loss"]):
        ax.set(title=title, xlabel="Epoch", ylabel="Cross entropy")
        ax.legend(fontsize=7)
    fig.suptitle(f"{dataset} (seed 42)")
    fig.tight_layout()
    fig.savefig(output / f"{dataset}_curves.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    paths = sorted(args.directory.glob("*/*/*/run.json"))
    runs = [json.loads(path.read_text()) for path in paths]
    completed = [run for run in runs if run["status"] == "complete"]
    rows = []

    for dataset in sorted({run["config"]["dataset"] for run in completed}):
        dataset_runs = [run for run in completed if run["config"]["dataset"] == dataset]
        baselines = {
            run["config"]["split_seed"]: run
            for run in dataset_runs
            if run["config"]["variant"] == "baseline"
        }
        variants = sorted({run["config"]["variant"] for run in dataset_runs})
        for variant in variants:
            group = [run for run in dataset_runs if run["config"]["variant"] == variant]
            rows.append(summarize_group(dataset, variant, group, baselines))
        plot_curves(dataset, dataset_runs, args.directory)

    if rows:
        with (args.directory / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "completed": len(completed),
        "failed": len(runs) - len(completed),
        "expected_main_runs": 75,
        "results": rows,
    }
    (args.directory / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{len(completed)} completed, {summary['failed']} failed")
    print(f"Saved summary to {args.directory}")


if __name__ == "__main__":
    main()
