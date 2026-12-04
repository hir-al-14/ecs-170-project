"""Paired, resumable Stage 5 experiments. See README.md for protocol."""
import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from local_code.stage_5_code.Ablation import VARIANTS, FeatureMLP, graph_operator
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Method_GCN import GCN


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def run(data, dataset, variant, seed, args, directory):
    config = dict(dataset=dataset, variant=variant, split_seed=seed, training_seed=seed,
                  edge_seed=seed + 10000, hidden=24, dropout=0.4, lr=0.012,
                  weight_decay=4e-4, epochs=args.epochs, patience=args.patience,
                  selection=args.selection, protocol_version=2, threads=args.threads)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'run.json'
    if path.exists():
        old = json.loads(path.read_text())
        if old['fingerprint'] != fingerprint:
            raise ValueError(f'Configuration differs from existing run: {path}')
        print('Reusing', directory, flush=True)
        return
    X, y = data['graph']['X'], data['graph']['y']
    splits = data['train_test_val']
    A, graph_stats = graph_operator(data['graph']['edge'], len(y), variant, seed + 10000)
    # Reproduction uses the instructor-loader operator exactly.
    if args.selection == 'final' and variant == 'baseline':
        A = data['graph']['utility']['A'].coalesce()
    torch.manual_seed(seed)
    model = (FeatureMLP if variant == 'mlp' else GCN)(X.shape[1], 24, int(y.max()) + 1, 0.4)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012, weight_decay=4e-4)
    criterion = torch.nn.CrossEntropyLoss()
    history = []
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    wait = 0
    started = time.perf_counter()
    status = 'complete'
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(X, A)[splits['idx_train']], y[splits['idx_train']])
        if not torch.isfinite(loss):
            status = 'nonfinite_training_loss'
            break
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            status = 'nonfinite_gradient'
            break
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(X, A)
            train_loss = criterion(logits[splits['idx_train']], y[splits['idx_train']]).item()
            val_loss = criterion(logits[splits['idx_val']], y[splits['idx_val']]).item()
            val_acc = (logits[splits['idx_val']].argmax(1) == y[splits['idx_val']]).float().mean().item()
        if not np.isfinite([train_loss, val_loss]).all():
            status = 'nonfinite_evaluation_loss'
            break
        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_accuracy=val_acc))
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            wait = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if args.selection == 'validation' and wait >= args.patience:
            break
    result = dict(config=config, fingerprint=fingerprint, status=status, graph=graph_stats,
                  history=history, splits={k: v.tolist() for k, v in splits.items()},
                  environment=dict(python=platform.python_version(), torch=torch.__version__, device='cpu'),
                  elapsed_seconds=time.perf_counter() - started)
    if status == 'complete':
        if args.selection == 'validation':
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            logits = model(X, A)[splits['idx_test']]
            test_loss = criterion(logits, y[splits['idx_test']]).item()
            predictions = logits.argmax(1).numpy()
        truth = y[splits['idx_test']].numpy()
        labels = sorted(set(y.tolist()))
        result.update(selected_epoch=best_epoch if args.selection == 'validation' else len(history),
                      metrics=dict(accuracy=accuracy_score(truth, predictions), macro_f1=f1_score(truth, predictions, average='macro', zero_division=0), test_loss=test_loss),
                      predictions=predictions.tolist(), truth=truth.tolist(),
                      class_report=classification_report(truth, predictions, labels=labels, output_dict=True, zero_division=0),
                      confusion_matrix=confusion_matrix(truth, predictions, labels=labels).tolist())
        torch.save(dict(state_dict=model.state_dict(), config=config), directory / 'model.pt')
    write_json(path, result)
    print(dataset, variant, seed, status, result.get('metrics'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['cora', 'citeseer', 'pubmed'], default=['cora', 'citeseer', 'pubmed'])
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(42, 47)))
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--selection', choices=['validation', 'final'], default='validation')
    parser.add_argument('--output', type=Path, default=ROOT / 'result/stage_5_result/hiral_ablation/main_v2')
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.threads) < 1:
        parser.error('epochs, patience, and threads must be positive')
    torch.set_num_threads(args.threads)
    for dataset in args.datasets:
        for seed in args.seeds:
            data = Dataset_Loader(seed=seed, dName=dataset).load()
            for variant in args.variants:
                run(data, dataset, variant, seed, args, args.output / dataset / variant / str(seed))

if __name__ == '__main__':
    main()
