import sys
from pathlib import Path

import torch
import torch.nn as nn

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))

from local_code.stage_5_code.Method_GCN import GCN


def test_gcn():
    torch.manual_seed(42)

    # Create a small graph with four nodes
    X = torch.randn(4, 5)

    A = torch.tensor([
        [0.5, 0.5, 0.0, 0.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.5, 0.5]
    ]).to_sparse()

    y = torch.tensor([0, 0, 1, 1])

    model = GCN(5, 8, 2, 0.4)

    # Check output shape and values
    model.eval()
    with torch.no_grad():
        out = model(X, A)

    assert out.shape == (4, 2)
    assert torch.isfinite(out).all()
    print("Output shape test passed.")

    # Check deterministic evaluation
    with torch.no_grad():
        out2 = model(X, A)

    assert torch.allclose(out, out2)
    print("Evaluation test passed.")

    # Check loss and gradients
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    optimizer.zero_grad()
    out = model(X, A)
    loss = loss_fn(out, y)
    loss.backward()

    assert torch.isfinite(loss)

    for p in model.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    print("Backward propagation test passed.")

    # Check parameter updates
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.step()

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, model.parameters())
    )

    print("Parameter update test passed.")
    print("All GCN tests passed!")


if __name__ == "__main__":
    test_gcn()
