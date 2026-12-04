import unittest
import numpy as np
import torch
from local_code.stage_5_code.Ablation import graph_operator, FeatureMLP
from local_code.stage_5_code.Method_GCN import GCN

class GraphTests(unittest.TestCase):
    def test_operators(self):
        edges = np.array([[0, 1], [1, 0], [1, 2]])
        a, stats = graph_operator(edges, 4, 'baseline', 42)
        expected = torch.tensor([[.5, 1/(6**.5), 0, 0], [1/(6**.5), 1/3, 1/(6**.5), 0], [0, 1/(6**.5), .5, 0], [0, 0, 0, 1]])
        torch.testing.assert_close(a.to_dense(), expected)
        self.assertEqual(stats['original_edge_pairs'], 2)
        no_loop, _ = graph_operator(edges, 4, 'no_self_loops', 42)
        self.assertTrue(torch.equal(no_loop.to_dense().diag(), torch.zeros(4)))
        self.assertTrue(torch.isfinite(no_loop.values()).all())
        raw, _ = graph_operator(edges, 4, 'no_normalization', 42)
        self.assertEqual(raw.to_dense()[1].sum().item(), 3)

    def test_repeated_links_keep_their_weights(self):
        edges = np.array([[0, 1], [0, 1], [1, 0], [1, 1]])
        operator, _ = graph_operator(edges, 2, 'no_normalization', 42)
        torch.testing.assert_close(
            operator.to_dense(), torch.tensor([[1., 2.], [2., 2.]])
        )

    def test_edge_removal(self):
        edges = np.array([[i,j] for i in range(6) for j in range(i+1,6)])
        a, stats = graph_operator(edges, 6, 'drop_edges_20', 42)
        b, _ = graph_operator(edges[::-1], 6, 'drop_edges_20', 42)
        torch.testing.assert_close(a.to_dense(), a.to_dense().T)
        torch.testing.assert_close(a.to_dense(), b.to_dense())
        self.assertEqual(stats['retained_edge_pairs'], 12)

    def test_mlp_matches_identity_gcn(self):
        torch.manual_seed(42)
        gcn, mlp = GCN(5, 8, 3, .4), FeatureMLP(5, 8, 3, .4)
        mlp.load_state_dict(gcn.state_dict())
        gcn.eval()
        mlp.eval()
        x = torch.randn(4, 5)
        torch.testing.assert_close(gcn(x, torch.eye(4).to_sparse()), mlp(x))

if __name__ == '__main__':
    unittest.main()
