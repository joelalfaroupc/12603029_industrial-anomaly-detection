"""Calibrate thresholds on held-out normal images and evaluate a frozen model on the test split."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader

from .data import MVTecDataset
from .inference import TOP_FRACTION, load_checkpoint, predict
from .training import fingerprint

# Thresholds come from normal images only, because a real factory rarely has labelled defects
# to tune on. They are percentiles of the scores on the calibration split.
IMAGE_QUANTILE = 0.95
PIXEL_QUANTILE = 0.995


def file_hash(path):
    """SHA-256 of a file, read in chunks so large checkpoints do not have to fit in memory."""
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def collect(root, manifest, checkpoint_path, split, device='cpu'):
    """Run the model over one split and return its predictions and the training config."""
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    if checkpoint['manifest_hash'] != fingerprint(manifest):
        raise ValueError('Manifest differs from training')
    config = checkpoint['config']
    dataset = MVTecDataset(root, manifest, split, size=config['size'])
    maps, scores, masks, labels, ids = [], [], [], [], []
    for batch in DataLoader(dataset, batch_size=config['batch_size']):
        anomaly_maps, image_scores = predict(model, batch['image'].to(device), config['method'])
        maps.extend(anomaly_maps.cpu().numpy())
        scores.extend(image_scores.cpu().numpy())
        masks.extend(batch['mask'][:, 0].numpy())
        labels.extend(batch['label'].numpy())
        ids.extend(batch['id'])
    predictions = {
        'maps': np.asarray(maps),
        'scores': np.asarray(scores),
        'masks': np.asarray(masks),
        'labels': np.asarray(labels),
        'ids': np.asarray(ids),
    }
    return predictions, config


def calibrate(root, manifest, checkpoint, output, device='cpu'):
    """Write the image and pixel thresholds of a checkpoint, linked to it by its hash."""
    predictions, _ = collect(root, manifest, checkpoint, 'calibration', device)
    thresholds = {
        'image': float(np.quantile(predictions['scores'], IMAGE_QUANTILE)),
        'pixel': float(np.quantile(predictions['maps'], PIXEL_QUANTILE)),
        'checkpoint_sha256': file_hash(checkpoint),
        'manifest_hash': fingerprint(manifest),
        'n_images': len(predictions['scores']),
        'image_quantile': IMAGE_QUANTILE,
        'pixel_quantile': PIXEL_QUANTILE,
        'quantile_method': 'linear',
        'comparison': '>=',
        'top_fraction': TOP_FRACTION,
        'top_rounding': 'ceil',
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(thresholds, indent=2))
    return thresholds


def rank_metrics(targets, scores):
    """AUROC and average precision; None when the metric is undefined for these targets."""
    return {
        'auroc': float(roc_auc_score(targets, scores)) if len(np.unique(targets)) == 2 else None,
        'ap': float(average_precision_score(targets, scores)) if np.any(targets) else None,
    }


def metrics(predictions, thresholds):
    """Threshold-free ranking metrics plus F1, IoU and Dice at the calibrated thresholds.

    IoU and Dice are averaged over defective images only; on normal images any flagged pixel
    is a false positive, which `normal_pixel_fpr` reports instead.
    """
    labels, scores, masks, maps = (predictions[key] for key in ('labels', 'scores', 'masks', 'maps'))
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        labels, scores >= thresholds['image'], average='binary', zero_division=0
    )
    flagged = maps >= thresholds['pixel']
    ious, dices = [], []
    for ground_truth, predicted, label in zip(masks.astype(bool), flagged, labels, strict=True):
        if label:
            intersection = np.logical_and(ground_truth, predicted).sum()
            ious.append(float(intersection / max(1, np.logical_or(ground_truth, predicted).sum())))
            dices.append(float(2 * intersection / max(1, ground_truth.sum() + predicted.sum())))
    # A tiny defect can disappear when its mask is resized; such images keep their label.
    lost_masks = (masks.reshape(len(masks), -1).sum(1) == 0) & (labels == 1)
    return {
        'image': {
            **rank_metrics(labels, scores),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1_score),
        },
        'pixel': rank_metrics(masks.flatten(), maps.flatten()),
        'mask_iou': float(np.mean(ious)) if ious else None,
        'mask_dice': float(np.mean(dices)) if dices else None,
        'normal_pixel_fpr': float(flagged[labels == 0].mean()) if np.any(labels == 0) else None,
        'n_images': len(labels),
        'positive_masks_lost_at_resize': int(lost_masks.sum()),
    }


def evaluate(root, manifest, checkpoint, thresholds_path, output, device='cpu'):
    """Evaluate on the official test split and save `metrics.json` and `predictions.npz`.

    Refuses thresholds that were calibrated for a different checkpoint or manifest.
    """
    thresholds = json.loads(Path(thresholds_path).read_text())
    if thresholds['checkpoint_sha256'] != file_hash(checkpoint) or thresholds['manifest_hash'] != fingerprint(manifest):
        raise ValueError('Thresholds belong to another checkpoint or manifest')
    predictions, config = collect(root, manifest, checkpoint, 'test', device)
    result = metrics(predictions, thresholds)
    result['run'] = {key: config[key] for key in ('method', 'category', 'seed', 'size')}
    result['checkpoint_sha256'] = thresholds['checkpoint_sha256']
    result['manifest_hash'] = thresholds['manifest_hash']
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'predictions.npz', **predictions)
    (output / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result
