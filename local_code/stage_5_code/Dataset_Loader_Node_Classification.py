'''
Concrete IO class for a specific dataset
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD
from pathlib import Path
from local_code.base_class.dataset import dataset
import torch
import numpy as np
import scipy.sparse as sp

class Dataset_Loader(dataset):
    data = None
    dataset_name = None

    def __init__(self, seed=42, dName=None, dDescription=None):
        super(Dataset_Loader, self).__init__(dName, dDescription)

        self.seed = seed
        self.dataset_name = dName

        # Locate the project root: ecs-170-project/
        project_root = Path(__file__).resolve().parents[2]

        # Locate the selected graph dataset.
        self.dataset_source_folder_path = (
                project_root / "data" / "stage_5_data" / dName
        )

        # Confirm that both required files exist.
        for filename in ("node", "link"):
            file_path = self.dataset_source_folder_path / filename
            if not file_path.is_file():
                raise FileNotFoundError(f"Missing dataset file: {file_path}")

    def adj_normalize(self, mx):
        """normalize sparse matrix"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -0.5).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        mx = r_mat_inv.dot(mx).dot(r_mat_inv)
        return mx

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        shape = torch.Size(sparse_mx.shape)
        return torch.sparse.FloatTensor(indices, values, shape)

    def encode_onehot(self, labels):
        classes = sorted(set(labels))
        classes_dict = {c: np.identity(len(classes))[i, :] for i, c in enumerate(classes)}
        onehot_labels = np.array(list(map(classes_dict.get, labels)), dtype=np.int32)
        return onehot_labels

    def load(self):
        """Load citation network dataset"""
        print('Loading {} dataset...'.format(self.dataset_name))

        # load node data from file
        idx_features_labels = np.genfromtxt("{}/node".format(self.dataset_source_folder_path), dtype=np.dtype(str))
        features = sp.csr_matrix(idx_features_labels[:, 1:-1], dtype=np.float32)
        onehot_labels = self.encode_onehot(idx_features_labels[:, -1])

        # load link data from file and build graph
        idx = np.array(idx_features_labels[:, 0], dtype=np.int32)
        idx_map = {j: i for i, j in enumerate(idx)}
        reverse_idx_map = {i: j for i, j in enumerate(idx)}
        edges_unordered = np.genfromtxt("{}/link".format(self.dataset_source_folder_path), dtype=np.int32)
        edges = np.array(list(map(idx_map.get, edges_unordered.flatten())), dtype=np.int32).reshape(edges_unordered.shape)
        adj = sp.coo_matrix((np.ones(edges.shape[0]), (edges[:, 0], edges[:, 1])), shape=(onehot_labels.shape[0], onehot_labels.shape[0]), dtype=np.float32)
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        norm_adj = self.adj_normalize(adj + sp.eye(adj.shape[0]))

        # convert to pytorch tensors
        features = torch.FloatTensor(np.array(features.todense()))
        labels = torch.LongTensor(np.where(onehot_labels)[1])
        adj = self.sparse_mx_to_torch_sparse_tensor(norm_adj)

        '''
        Randomly selects nodes instead of taking fixed ranges.
        Selects the required number of nodes from each class.
        Prevents overlap between training, validation, and testing sets for the three main datasets.
        Makes the partitions reproducible using the random seed.
        Checks whether each class has enough nodes before sampling.
        '''
        if self.dataset_name in ('cora', 'citeseer', 'pubmed'):

            # Required number of nodes per class
            train_per_class = 20
            test_per_class = 150 if self.dataset_name == 'cora' else 200

            # Separate validation nodes (our chosen setting)
            val_per_class = 10

            # Reproducible random number generator
            rng = np.random.default_rng(self.seed)

            # Convert labels to NumPy for indexing
            y_numpy = labels.numpy()

            # Store selected node indices
            idx_train = []
            idx_test = []
            idx_val = []

            # Sample nodes separately from each class
            for cls in np.unique(y_numpy):

                # Find all nodes belonging to this class
                class_indices = np.flatnonzero(y_numpy == cls)

                # Total nodes required from this class
                required = train_per_class + test_per_class + val_per_class

                if len(class_indices) < required:
                    raise ValueError(
                        f"Class {cls} has only {len(class_indices)} nodes; "
                        f"{required} required."
                    )

                # Randomly shuffle indices within the class
                shuffled = rng.permutation(class_indices)

                # Select disjoint training nodes
                idx_train.extend(
                    shuffled[:train_per_class]
                )

                # Select disjoint testing nodes
                idx_test.extend(
                    shuffled[train_per_class:
                             train_per_class + test_per_class]
                )

                # Select disjoint validation nodes
                idx_val.extend(
                    shuffled[train_per_class + test_per_class:
                             required]
                )

            # Randomize ordering within each partition
            idx_train = rng.permutation(idx_train)
            idx_test = rng.permutation(idx_test)
            idx_val = rng.permutation(idx_val)

        elif self.dataset_name == 'cora-small':
            # Preserve the instructor's original toy-dataset example
            idx_train = range(5)
            idx_val = range(5, 10)
            idx_test = range(5, 10)

        else:
            raise ValueError(
                f"Unsupported dataset: {self.dataset_name}"
            )

        idx_train = torch.LongTensor(idx_train)
        idx_val = torch.LongTensor(idx_val)
        idx_test = torch.LongTensor(idx_test)
        # get the training nodes/testing nodes
        # train_x = features[idx_train]
        # val_x = features[idx_val]
        # test_x = features[idx_test]
        # print(train_x, val_x, test_x)

        train_test_val = {'idx_train': idx_train, 'idx_test': idx_test, 'idx_val': idx_val}
        graph = {'node': idx_map, 'edge': edges, 'X': features, 'y': labels, 'utility': {'A': adj, 'reverse_idx': reverse_idx_map}}
        return {'graph': graph, 'train_test_val': train_test_val}
