"""Controlled graph transformations for the Stage 5 study."""
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ('baseline', 'mlp', 'no_self_loops', 'no_normalization', 'drop_edges_20')


def graph_operator(edges, n_nodes, variant, seed):
    if variant not in VARIANTS:
        raise ValueError(variant)
    # Deduplicate undirected pairs; self-loops are handled separately.
    pairs = np.unique(np.sort(np.asarray(edges), axis=1), axis=0)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    original_pairs = len(pairs)
    if variant == 'drop_edges_20':
        rng = np.random.default_rng(seed)
        removed = rng.choice(len(pairs), size=int(0.2 * len(pairs)), replace=False)
        pairs = np.delete(pairs, removed, axis=0)
    edges = np.asarray(edges)
    adj = sp.coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    # Match the team loader: repeated links are weights, not binary edges.
    adj = adj.maximum(adj.T)
    if variant == 'drop_edges_20':
        keep = {tuple(pair) for pair in pairs.tolist()}
        coo = adj.tocoo()
        mask = np.array([
            i == j or (min(i, j), max(i, j)) in keep
            for i, j in zip(coo.row, coo.col)
        ])
        adj = sp.coo_matrix(
            (coo.data[mask], (coo.row[mask], coo.col[mask])),
            shape=adj.shape,
        ).tocsr()
    if variant == 'no_self_loops':
        adj.setdiag(0)
        adj.eliminate_zeros()
    if variant == 'mlp':
        adj = sp.eye(n_nodes, format='csr')
    else:
        if variant != 'no_self_loops':
            adj = adj + sp.eye(n_nodes, format='csr')
        if variant != 'no_normalization':
            degree = np.asarray(adj.sum(1)).ravel()
            inv = np.zeros_like(degree)
            np.power(degree, -0.5, out=inv, where=degree > 0)
            adj = sp.diags(inv) @ adj @ sp.diags(inv)
    coo = adj.tocoo()
    operator = torch.sparse_coo_tensor(
        torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long),
        torch.tensor(coo.data, dtype=torch.float32), (n_nodes, n_nodes)).coalesce()
    return operator, {'original_edge_pairs': original_pairs, 'retained_edge_pairs': len(pairs),
                      'operator_nonzeros': operator._nnz()}


class FeatureMLP(nn.Module):
    """Same trainable layers as GCN, without graph aggregation."""
    def __init__(self, n_in, n_hid, n_out, drop):
        super().__init__()
        self.gc1 = nn.Linear(n_in, n_hid)
        self.gc2 = nn.Linear(n_hid, n_out)
        self.drop = drop

    def forward(self, x, adj=None):
        return self.gc2(F.dropout(F.relu(self.gc1(x)), p=self.drop, training=self.training))
