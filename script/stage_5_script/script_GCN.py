import sys
import json
from pathlib import Path
import torch
import torch.nn as nn

# path setup so we can import from local_code
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import GCN

result_dir = root / 'result' / 'stage_5_result'
result_dir.mkdir(parents=True, exist_ok=True)

EPOCHS = 200

for name in ['cora', 'citeseer', 'pubmed']:
    torch.manual_seed(42)

    # load graph and the train/test node indices
    data = Dataset_Loader(seed=42, dName=name).load()
    X = data['graph']['X']
    A = data['graph']['utility']['A']
    y = data['graph']['y']
    idx_train = data['train_test_val']['idx_train']
    idx_test = data['train_test_val']['idx_test']

    # same settings as bob's model
    model = GCN(X.shape[1], 24, int(y.max()) + 1, 0.4)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.012, weight_decay=4e-4)

    train_losses = []
    test_losses = []

    for epoch in range(EPOCHS):
        # train step, loss only on the training nodes
        model.train()
        opt.zero_grad()
        out = model(X, A)
        loss = loss_fn(out[idx_train], y[idx_train])
        loss.backward()
        opt.step()

        # test loss for the convergence plot (no gradient)
        model.eval()
        with torch.no_grad():
            out = model(X, A)
            test_loss = loss_fn(out[idx_test], y[idx_test])

        train_losses.append(loss.item())
        test_losses.append(test_loss.item())

    # final test accuracy
    pred = out[idx_test].argmax(dim=1)
    acc = (pred == y[idx_test]).float().mean().item()
    print(name, 'test accuracy:', round(acc, 4))

    # save losses so the plot script can read them
    log = {'train_loss': train_losses, 'test_loss': test_losses, 'test_accuracy': acc}
    with open(result_dir / (name + '_training_log.json'), 'w') as f:
        json.dump(log, f)