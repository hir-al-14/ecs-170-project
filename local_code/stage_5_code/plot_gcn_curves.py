import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# script_GCN.py saves the training logs for each dataset here
here = os.path.dirname(os.path.abspath(__file__))
result_dir = os.path.join(here, '..', '..', 'result', 'stage_5_result')

for name in ['cora', 'citeseer', 'pubmed']:
    log_path = os.path.join(result_dir, name + '_training_log.json')
    # skip datasets that are not trained yet
    if not os.path.exists(log_path):
        print('no log yet for', name)
        continue

    with open(log_path) as f:
        log = json.load(f)

    epochs = range(1, len(log['train_loss']) + 1)

    # train and test loss together so we can see overfitting
    plt.figure()
    plt.plot(epochs, log['train_loss'], label='train loss')
    plt.plot(epochs, log['test_loss'], label='test loss')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.title('GCN ' + name.capitalize() + ' Learning Curve')
    plt.legend()
    plt.grid(True)

    save_path = os.path.join(result_dir, name + '_learning_curve.png')
    plt.savefig(save_path)
    plt.close()
    print('saved', save_path)