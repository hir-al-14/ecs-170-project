import sys
from pathlib import Path

# Find the project root: ecs-170-project/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Add the project root to Python's module search path
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader

def main():
    # Initialize the Cora dataset loader.
    loader = Dataset_Loader(seed=42, dName="cora")

    # Load the graph and node partitions.
    data = loader.load()

    graph = data["graph"]
    splits = data["train_test_val"]

    X = graph["X"]
    A = graph["utility"]["A"]
    y = graph["y"]

    idx_train = splits["idx_train"]
    idx_val = splits["idx_val"]
    idx_test = splits["idx_test"]

    # Verify graph dimensions.
    print("\nGraph dimensions:")
    print("Features:", X.shape)
    print("Adjacency:", A.shape)
    print("Labels:", y.shape)

    # Verify node partitions.
    print("\nDataset partitions:")
    print("Training:", len(idx_train))
    print("Validation:", len(idx_val))
    print("Testing:", len(idx_test))

    # Check that each class is represented equally.
    num_classes = len(torch.unique(y))

    print("\nTraining per class:",
          torch.bincount(y[idx_train], minlength=num_classes).tolist())

    print("Testing per class:",
          torch.bincount(y[idx_test], minlength=num_classes).tolist())

    # Ensure partitions do not overlap.
    train = set(idx_train.tolist())
    val = set(idx_val.tolist())
    test = set(idx_test.tolist())

    print("\nNo partition overlap:",
          train.isdisjoint(val)
          and train.isdisjoint(test)
          and val.isdisjoint(test))

if __name__ == "__main__":
    main()