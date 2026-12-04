"""Two-layer GCN; importing this module does not load data or train."""
import torch
import torch.nn as nn
import torch.nn.functional as F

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

