import sys
import json
import copy
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import GCN

result_dir = root / "result" / "stage_5_result" / "improved_experiments"
result_dir.mkdir(parents=True, exist_ok=True)

EPOCHS = 200
PATIENCE = 30
SEED = 42

configs = {
    "baseline": {
        "hidden": 24,
        "dropout": 0.4,
        "lr": 0.012,
        "weight_decay": 4e-4,
        "early_stopping": False
    },
    "improved": {
        "hidden": 24,
        "dropout": 0.5,
        "lr": 0.01,
        "weight_decay": 5e-4,
        "early_stopping": True
    }
}


def run_experiment(data, name, config_name, config):
    torch.manual_seed(SEED)

    X = data["graph"]["X"]
    A = data["graph"]["utility"]["A"]
    y = data["graph"]["y"]

    idx_train = data["train_test_val"]["idx_train"]
    idx_val = data["train_test_val"]["idx_val"]
    idx_test = data["train_test_val"]["idx_test"]

    model = GCN(
        X.shape[1],
        config["hidden"],
        int(y.max()) + 1,
        config["dropout"]
    )

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(EPOCHS):

        # Training
        model.train()
        optimizer.zero_grad()

        out = model(X, A)
        loss = loss_fn(out[idx_train], y[idx_train])

        loss.backward()
        optimizer.step()

        # Evaluate training and validation nodes
        model.eval()

        with torch.no_grad():
            out = model(X, A)

            train_loss = loss_fn(
                out[idx_train], y[idx_train]
            ).item()

            val_loss = loss_fn(
                out[idx_val], y[idx_val]
            ).item()

            train_acc = (
                out[idx_train].argmax(dim=1)
                == y[idx_train]
            ).float().mean().item()

            val_acc = (
                out[idx_val].argmax(dim=1)
                == y[idx_val]
            ).float().mean().item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        # Save the best validation model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            wait = 0
        else:
            wait += 1

        if (epoch + 1) % 20 == 0:
            print(
                f"{name} | {config_name} | "
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f}"
            )

        # Early stopping
        if config["early_stopping"] and wait >= PATIENCE:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    if config["early_stopping"]:
        model.load_state_dict(best_state)
        selected_epoch = best_epoch
    else:
        selected_epoch = len(train_losses)

    # Evaluate the selected model on the test nodes
    model.eval()

    with torch.no_grad():
        out = model(X, A)

        test_loss = loss_fn(
            out[idx_test], y[idx_test]
        ).item()

        pred = out[idx_test].argmax(dim=1).cpu().numpy()
        true = y[idx_test].cpu().numpy()

    metrics = {
        "accuracy": float(accuracy_score(true, pred)),
        "precision": float(
            precision_score(
                true, pred, average="macro", zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                true, pred, average="macro", zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                true, pred, average="macro", zero_division=0
            )
        ),
        "test_loss": test_loss,
        "epochs_trained": len(train_losses),
        "selected_epoch": selected_epoch
    }

    log = {
        "dataset": name,
        "configuration": config,
        "train_loss": train_losses,
        "val_loss": val_losses,
        "train_accuracy": train_accs,
        "val_accuracy": val_accs,
        "metrics": metrics
    }

    filename = f"{name}_{config_name}_log.json"

    with open(result_dir / filename, "w") as f:
        json.dump(log, f, indent=4)

    print(f"\n{name} - {config_name}")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print(f"Test Loss: {metrics['test_loss']:.4f}\n")

    return log


def plot_results(name, results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for config_name, log in results.items():
        epochs = range(1, len(log["train_loss"]) + 1)

        axes[0].plot(
            epochs,
            log["train_loss"],
            label=f"{config_name} train"
        )

        axes[0].plot(
            epochs,
            log["val_loss"],
            linestyle="--",
            label=f"{config_name} validation"
        )

        axes[1].plot(
            epochs,
            log["val_accuracy"],
            label=config_name
        )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"{name.capitalize()} GCN Comparison")
    fig.tight_layout()

    fig.savefig(
        result_dir / f"{name}_learning_curve.png",
        dpi=200
    )

    plt.close(fig)


def main():
    comparison = {}

    for name in ["cora", "citeseer", "pubmed"]:
        data = Dataset_Loader(
            seed=SEED, dName=name
        ).load()

        results = {}

        for config_name, config in configs.items():
            results[config_name] = run_experiment(
                data, name, config_name, config
            )

        plot_results(name, results)

        comparison[name] = {
            key: value["metrics"]
            for key, value in results.items()
        }

    with open(result_dir / "comparison.json", "w") as f:
        json.dump(comparison, f, indent=4)

    print("All experiments completed.")
    print(f"Results saved to: {result_dir}")


if __name__ == "__main__":
    main()
