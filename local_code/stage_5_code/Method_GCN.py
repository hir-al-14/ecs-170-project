import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

# path setup
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader

torch.manual_seed(42)

data = Dataset_Loader(seed=42, dName="cora").load()
X = data["graph"]["X"]
A = data["graph"]["utility"]["A"]
y = data["graph"]["y"]
idx_train = data["train_test_val"]["idx_train"]
idx_val = data["train_test_val"]["idx_val"]
idx_test = data["train_test_val"]["idx_test"]

# model define
class GCN(nn.Module):
    def __init__(self, n_in, n_hid, n_out, drop):
        super().__init__()
        self.gc1 = nn.Linear(n_in, n_hid)
        self.gc2 = nn.Linear(n_hid, n_out)
        self.drop = drop

    def forward(self, x, adj):
        x = F.relu(self.gc1(torch.sparse.mm(adj, x)))
        x = F.dropout(x, p=self.drop, training=self.training) # reduce overfitting
        return self.gc2(torch.sparse.mm(adj, x))

# model setup with loss and optimizer
model = GCN(X.shape[1], 24, int(y.max()) + 1, 0.4)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=0.012, weight_decay=4e-4)

# training loop and evaluation
#