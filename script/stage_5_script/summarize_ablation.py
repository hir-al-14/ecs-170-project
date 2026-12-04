"""Summarize completed paired runs and create report figures."""
import argparse
import csv
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/stage5-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    runs = [json.loads(p.read_text()) for p in sorted(args.directory.glob('*/*/*/run.json'))]
    complete = [r for r in runs if r['status'] == 'complete']
    rows = []
    for dataset in sorted({r['config']['dataset'] for r in complete}):
        selected = [r for r in complete if r['config']['dataset'] == dataset]
        base = {r['config']['split_seed']: r for r in selected if r['config']['variant'] == 'baseline'}
        for variant in sorted({r['config']['variant'] for r in selected}):
            group = [r for r in selected if r['config']['variant'] == variant]
            row = dict(dataset=dataset, variant=variant, n=len(group))
            for metric in ['accuracy', 'macro_f1']:
                values = [r['metrics'][metric] for r in group]
                row[metric+'_mean'] = float(np.mean(values))
                row[metric+'_std'] = float(np.std(values, ddof=1)) if len(values)>1 else 0.
                paired = [r['metrics'][metric]-base[r['config']['split_seed']]['metrics'][metric] for r in group if r['config']['split_seed'] in base]
                row[metric+'_paired_delta'] = float(np.mean(paired)) if paired else None
            rows.append(row)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for r in selected:
            if r['config']['split_seed'] != 42:
                continue
            h = r['history']
            axes[0].plot([x['epoch'] for x in h], [x['val_loss'] for x in h], label=r['config']['variant'])
            axes[1].plot([x['epoch'] for x in h], [x['train_loss'] for x in h], label=r['config']['variant'])
            if r['config']['variant'] == 'baseline':
                matrix = np.asarray(r['confusion_matrix'], dtype=float)
                matrix /= matrix.sum(axis=1, keepdims=True)
                f, a = plt.subplots()
                im=a.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
                a.set(xlabel='Predicted class index', ylabel='True class index', title=dataset+' baseline, seed 42')
                f.colorbar(im, ax=a); f.tight_layout()
                f.savefig(args.directory / (dataset+'_confusion.png')); plt.close(f)
        for ax, title in zip(axes, ['Validation loss', 'Training loss']):
            ax.set(title=title, xlabel='Epoch', ylabel='Cross entropy'); ax.legend(fontsize=7)
        fig.suptitle(dataset+' (seed 42)'); fig.tight_layout()
        fig.savefig(args.directory / (dataset+'_curves.png')); plt.close(fig)
    if rows:
        with (args.directory/'summary.csv').open('w') as f:
            writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (args.directory/'summary.json').write_text(json.dumps(dict(completed=len(complete), failed=len(runs)-len(complete), expected_main_runs=75, results=rows), indent=2))
    print(f'{len(complete)} completed, {len(runs)-len(complete)} failed; summary saved to {args.directory}')

if __name__ == '__main__':
    main()
