"""Tests for pre-processing, synthetic defects, metrics and a tiny end-to-end training run on the CPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from industrial_anomaly import training
from industrial_anomaly.augmentations import synthesize
from industrial_anomaly.data import SPLITS, MVTecDataset, prepare
from industrial_anomaly.evaluation import calibrate, evaluate, metrics, rank_metrics
from industrial_anomaly.inference import load_checkpoint, predict
from industrial_anomaly.models import build_model, segmentation_loss

torch.set_num_threads(1)


@pytest.fixture
def dataset(tmp_path):
    """A random 32x32 'bottle' category: 20 normal training images, 2 normal and 2 defective test images."""
    rng = np.random.default_rng(20)
    for folder, image_count in [('train/good', 20), ('test/good', 2), ('test/crack', 2)]:
        directory = tmp_path / 'bottle' / folder
        directory.mkdir(parents=True)
        for index in range(image_count):
            image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            Image.fromarray(image).save(directory / f'{index:03}.png')
            if folder == 'test/crack':
                mask_directory = tmp_path / 'bottle/ground_truth/crack'
                mask_directory.mkdir(parents=True, exist_ok=True)
                mask = np.zeros((32, 32), dtype=np.uint8)
                mask[10:15, 10:20] = 255
                Image.fromarray(mask).save(mask_directory / f'{index:03}_mask.png')
    manifest = prepare(tmp_path, 'bottle', tmp_path / 'manifest.json')
    return tmp_path, manifest


def tiny_config(method):
    return {
        'method': method,
        'category': 'bottle',
        'seed': 42,
        'size': 32,
        'base_channels': 2,
        'batch_size': 4,
        'epochs': 2,
        'learning_rate': 0.001,
        'normal_probability': 0.5,
        'workers': 0,
    }


def test_splits_and_duplicate_leakage(dataset):
    root, manifest = dataset
    hashes_per_split = [
        {record['sha256'] for record in manifest['records'] if record['split'] == split} for split in SPLITS
    ]
    for first in range(len(SPLITS)):
        for second in range(first):
            assert hashes_per_split[first].isdisjoint(hashes_per_split[second])
    Image.open(root / 'bottle/train/good/000.png').save(root / 'bottle/test/good/copy.png')
    with pytest.raises(ValueError, match='Duplicate'):
        prepare(root, 'bottle', root / 'bad.json')


@pytest.mark.parametrize('method', ['seg-cp', 'seg-tex'])
def test_synthetic_support_and_determinism(method):
    """Only masked pixels change, the area stays in range and the same seed gives the same defect."""
    image = torch.rand(3, 64, 64)
    original = image.clone()
    for seed in range(20):
        altered, mask, _ = synthesize(image, method, np.random.default_rng(seed))
        assert torch.equal(image, original)
        assert torch.equal(altered * (1 - mask), image * (1 - mask))
        assert 0.005 <= mask.mean() <= 0.17
        assert (altered - image).abs().sum() > 0
        repeated, repeated_mask, _ = synthesize(image, method, np.random.default_rng(seed))
        assert torch.equal(altered, repeated) and torch.equal(mask, repeated_mask)


def test_mixed_bank_and_losses(dataset):
    root, manifest = dataset
    validation_set = MVTecDataset(root, manifest, 'val', size=32, mixed_validation=True, seed=2026)
    assert [validation_set[index]['label'] for index in range(4)] == [0, 0, 1, 1]
    logits = torch.zeros(2, 1, 32, 32, requires_grad=True)
    loss = segmentation_loss(logits, torch.zeros_like(logits))
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    for method in ('ae', 'seg-cp', 'seg-tex'):
        model = build_model(tiny_config(method))
        maps, scores = predict(model, torch.rand(2, 3, 32, 32), method)
        assert maps.shape == (2, 32, 32) and scores.shape == (2,)


@pytest.mark.parametrize('method', ['ae', 'seg-cp', 'seg-tex'])
def test_train_calibrate_evaluate(dataset, method):
    root, manifest = dataset
    run = root / method
    history = training.train(root, manifest, tiny_config(method), run, device='cpu')
    assert len(history) == 2
    thresholds = calibrate(root, manifest, run / 'best.pt', run / 'thresholds.json')
    result = evaluate(root, manifest, run / 'best.pt', run / 'thresholds.json', run / 'evaluation')
    assert result['n_images'] == 4
    assert 0 <= result['image']['auroc'] <= 1
    assert thresholds['n_images'] == 3
    invalid = {**thresholds, 'checkpoint_sha256': 'wrong'}
    (run / 'invalid_thresholds.json').write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match='another checkpoint'):
        evaluate(root, manifest, run / 'best.pt', run / 'invalid_thresholds.json', run / 'invalid')
    with pytest.raises(ValueError, match='Run exists'):
        training.train(root, manifest, tiny_config(method), run)


def test_resume_exact_epoch_boundary(dataset, monkeypatch):
    """A run interrupted after epoch 1 and resumed must end with the same weights as an uninterrupted run."""
    root, manifest = dataset
    config = tiny_config('seg-tex')
    training.train(root, manifest, config, root / 'continuous', device='cpu')
    original_save = training.atomic_save

    def save_then_interrupt(payload, path):
        original_save(payload, path)
        if Path(path).name == 'last.pt' and payload['epoch'] == 0:
            raise InterruptedError('Simulated session loss')

    monkeypatch.setattr(training, 'atomic_save', save_then_interrupt)
    with pytest.raises(InterruptedError):
        training.train(root, manifest, config, root / 'resumed', device='cpu')
    monkeypatch.setattr(training, 'atomic_save', original_save)
    training.train(root, manifest, config, root / 'resumed', resume=True, device='cpu')
    _, continuous = load_checkpoint(root / 'continuous/last.pt')
    _, resumed = load_checkpoint(root / 'resumed/last.pt')
    for name in continuous['model']:
        assert torch.equal(continuous['model'][name], resumed['model'][name]), name
    assert continuous['history'][-1]['val_loss'] == resumed['history'][-1]['val_loss']
    with pytest.raises(ValueError, match='Resume requires'):
        training.train(root, manifest, {**config, 'seed': 43}, root / 'resumed', resume=True, device='cpu')


def test_metrics_known_cases():
    assert rank_metrics([0, 1], [0.0, 1.0]) == {'auroc': 1.0, 'ap': 1.0}
    assert rank_metrics([0, 0], [0.0, 1.0]) == {'auroc': None, 'ap': None}
    assert rank_metrics([0, 1], [0.5, 0.5]) == {'auroc': 0.5, 'ap': 0.5}


def test_reduced_mask_keeps_image_label(dataset):
    """A defect that vanishes when the mask is downsized still counts as a defective image."""
    root, manifest = dataset
    path = root / 'bottle/ground_truth/crack/000_mask.png'
    tiny_mask = np.zeros((32, 32), dtype=np.uint8)
    tiny_mask[0, 0] = 255  # Not selected when reducing 32 -> 16 with nearest neighbour.
    Image.fromarray(tiny_mask).save(path)
    test_set = MVTecDataset(root, manifest, 'test', size=16)
    sample = next(test_set[index] for index in range(len(test_set)) if test_set[index]['id'].endswith('crack/000.png'))
    assert sample['label'] == 1
    assert not sample['mask'].any()
    predictions = {
        'labels': np.array([1]),
        'scores': np.array([0.1]),
        'masks': np.zeros((1, 16, 16)),
        'maps': np.zeros((1, 16, 16)),
    }
    result = metrics(predictions, {'image': 0.5, 'pixel': 0.5})
    assert result['positive_masks_lost_at_resize'] == 1
    assert result['mask_iou'] == 0 and result['mask_dice'] == 0


def test_mixed_positive_loss_gradients():
    """In a batch with one defective and one normal image, both get a sensible gradient."""
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    masks = torch.zeros_like(logits)
    masks[0, :, 2:5, 2:5] = 1
    loss = segmentation_loss(logits, masks)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 3, 3] < 0
    assert logits.grad[1, 0, 3, 3] > 0
