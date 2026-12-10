"""Run the full campaign: 3 methods x 2 categories x 3 seeds = 18 models.

Every model is trained and calibrated first. The test split is only evaluated afterwards, so no
training or threshold decision can depend on test results. Each step is skipped when its output
already exists, which lets the script resume after a Colab disconnection.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

from industrial_anomaly import training
from industrial_anomaly.evaluation import calibrate, evaluate
from industrial_anomaly.inference import load_checkpoint, predict

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be chosen before pyplot is imported)
from PIL import Image  # noqa: E402

METHODS = ('ae', 'seg-cp', 'seg-tex')
CATEGORIES = ('bottle', 'carpet')
SEEDS = (42, 43, 44)
CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'
METRIC_NAMES = ('image_auroc', 'image_ap', 'image_f1', 'pixel_auroc', 'pixel_ap', 'mask_iou', 'mask_dice')


def config_for(method, category, seed):
    config = yaml.safe_load((CONFIG_DIR / f'{method}_{category}.yaml').read_text())
    config['seed'] = seed
    return config


def run_name(config):
    return f'{config["method"]}_{config["category"]}_s{config["seed"]}_main'


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def plot_history(run):
    """Save the training and validation loss curves, used to spot over- or underfitting."""
    history = json.loads((run / 'history.json').read_text())
    epochs = [entry['epoch'] for entry in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [entry['train_loss'] for entry in history], label='Training loss')
    ax.plot(epochs, [entry['val_loss'] for entry in history], label='Validation loss')
    ax.set(xlabel='Epoch', ylabel='Loss', title=run.name)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run / 'learning-curve.png', dpi=150)
    plt.close(fig)


def measure_inference(run, device, warmup=10, repeats=30):
    """Median and 95th-percentile latency of one 256x256 image, after a warm-up."""
    model, checkpoint = load_checkpoint(run / 'best.pt', device)
    config = checkpoint['config']
    image = torch.zeros(1, 3, config['size'], config['size'], device=device)
    for _ in range(warmup):
        predict(model, image, config['method'])
    if device == 'cuda':
        torch.cuda.synchronize()
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        predict(model, image, config['method'])
        if device == 'cuda':
            torch.cuda.synchronize()
        durations.append((time.perf_counter() - started) * 1000)
    save_json(
        run / 'inference-timing.json',
        {
            'device': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
            'batch_size': 1,
            'image_size': config['size'],
            'warmup': warmup,
            'repeats': repeats,
            'excludes': 'Image loading and preprocessing',
            'median_ms': float(np.median(durations)),
            'p95_ms': float(np.quantile(durations, 0.95)),
        },
    )


def plot_errors(root, run, count=4):
    """Plot the misclassified test images whose scores are furthest from the threshold."""
    predictions = np.load(run / 'evaluation' / 'predictions.npz')
    threshold = json.loads((run / 'thresholds.json').read_text())
    scores, labels = predictions['scores'], predictions['labels']
    misclassified = np.flatnonzero((scores >= threshold['image']) != labels)
    worst = sorted(misclassified, key=lambda index: abs(float(scores[index]) - threshold['image']), reverse=True)
    worst = worst[:count]
    save_json(
        run / 'evaluation' / 'errors.json',
        [
            {'id': str(predictions['ids'][index]), 'label': int(labels[index]), 'score': float(scores[index])}
            for index in worst
        ],
    )
    if not worst:
        return
    fig, axes = plt.subplots(len(worst), 3, figsize=(9, 3 * len(worst)), squeeze=False)
    for row, index in enumerate(worst):
        with Image.open(root / str(predictions['ids'][index])) as image:
            axes[row, 0].imshow(image)
        axes[row, 0].set_title(f'Label {labels[index]}, score {scores[index]:.4f}')
        # Fixed colour scale (0 to 2x the pixel threshold) so maps of different images are comparable.
        color_limit = max(2 * threshold['pixel'], 1e-8)
        axes[row, 1].imshow(predictions['maps'][index], cmap='inferno', vmin=0, vmax=color_limit)
        axes[row, 1].set_title('Anomaly map')
        axes[row, 2].imshow(predictions['masks'][index], cmap='gray', vmin=0, vmax=1)
        axes[row, 2].set_title('Ground truth')
        for ax in axes[row]:
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(run / 'evaluation' / 'representative-errors.png', dpi=120)
    plt.close(fig)


def summarize(rows):
    """Mean and sample standard deviation over seeds.

    Within each seed the two categories are averaged first, so the spread reflects seed-to-seed
    variation only. Per-category numbers are in results.csv.
    """
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for metric in METRIC_NAMES:
            per_seed = [
                float(np.mean([row[metric] for row in rows if row['method'] == method and row['seed'] == seed]))
                for seed in SEEDS
            ]
            summary[method][metric] = {
                'mean': float(np.mean(per_seed)),
                'std': float(np.std(per_seed, ddof=1)),
                'per_seed': per_seed,
            }
    return summary


def run_campaign(arguments):
    device = arguments.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    arguments.output.mkdir(parents=True, exist_ok=True)
    configs = [config_for(method, category, seed) for seed in SEEDS for category in CATEGORIES for method in METHODS]

    def load_manifest(category):
        return json.loads((arguments.manifests / f'{category}.json').read_text())

    for config in configs:
        run = arguments.output / 'runs' / run_name(config)
        history_path = run / 'history.json'
        finished_epochs = len(json.loads(history_path.read_text())) if history_path.exists() else 0
        if finished_epochs < config['epochs']:
            manifest = load_manifest(config['category'])
            training.train(arguments.root, manifest, config, run, resume=(run / 'last.pt').exists(), device=device)
        if not (run / 'learning-curve.png').exists():
            plot_history(run)
        if not (run / 'thresholds.json').exists():
            calibrate(
                arguments.root, load_manifest(config['category']), run / 'best.pt', run / 'thresholds.json', device
            )
        if not (run / 'inference-timing.json').exists():
            measure_inference(run, device)

    rows = []
    for config in configs:
        run = arguments.output / 'runs' / run_name(config)
        metrics_path = run / 'evaluation' / 'metrics.json'
        if metrics_path.exists():
            result = json.loads(metrics_path.read_text())
        else:
            manifest = load_manifest(config['category'])
            result = evaluate(
                arguments.root, manifest, run / 'best.pt', run / 'thresholds.json', run / 'evaluation', device
            )
        plot_errors(arguments.root, run)
        rows.append(
            {
                'method': config['method'],
                'category': config['category'],
                'seed': config['seed'],
                'image_auroc': result['image']['auroc'],
                'image_ap': result['image']['ap'],
                'image_f1': result['image']['f1'],
                'pixel_auroc': result['pixel']['auroc'],
                'pixel_ap': result['pixel']['ap'],
                'mask_iou': result['mask_iou'],
                'mask_dice': result['mask_dice'],
            }
        )

    save_json(arguments.output / 'results.json', rows)
    with (arguments.output / 'results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(arguments.output / 'summary.json', summarize(rows))
    save_json(
        arguments.output / 'status.json',
        {
            'state': 'complete',
            'completed_runs': len(configs),
            'evaluated_runs': len(rows),
            'total_runs': len(configs),
            'updated_unix': time.time(),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='MVTec AD root folder')
    parser.add_argument('--manifests', type=Path, required=True, help='folder with bottle.json and carpet.json')
    parser.add_argument('--output', type=Path, required=True, help='campaign folder, e.g. campaign-v1')
    parser.add_argument('--device', default=None)
    run_campaign(parser.parse_args())


if __name__ == '__main__':
    main()
