"""Audit the dataset and keep training, validation, calibration and test images separate."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .augmentations import synthesize

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
SPLITS = ('train', 'val', 'calibration', 'test')
VALIDATION_FRACTION = 0.15
CALIBRATION_FRACTION = 0.15
# Image counts reported in the MVTec AD paper, used to detect an incomplete download.
EXPECTED_COUNTS = {
    'bottle': {'train_normal': 209, 'test_normal': 20, 'test_anomalous': 63},
    'carpet': {'train_normal': 280, 'test_normal': 28, 'test_anomalous': 89},
}


def load_image(path, size):
    """Load an image as a float tensor of shape (3, size, size) with values in [0, 1]."""
    with Image.open(path) as opened:
        resized = opened.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(resized, dtype=np.float32) / 255).permute(2, 0, 1)


def prepare(root, category, output, seed=2026):
    """Audit one MVTec AD category and write a manifest with a 70/15/15 split of the normal images.

    Images are grouped by a hash of their decoded pixels, so identical images saved under
    different names always land in the same split and cannot leak between train and test.
    """
    root = Path(root)
    records, groups = [], {}
    for official_split in ('train', 'test'):
        directory = root / category / official_split
        if not directory.is_dir():
            raise ValueError(f'Missing directory: {directory}')
        for path in sorted(directory.rglob('*')):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            defect = path.parent.name
            if official_split == 'train' and defect != 'good':
                raise ValueError('Only train/good is allowed')
            with Image.open(path) as opened:
                rgb = opened.convert('RGB')
                digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                dimensions = rgb.size
            mask = None
            if defect != 'good':
                target = root / category / 'ground_truth' / defect / f'{path.stem}_mask.png'
                with Image.open(target) as opened:
                    if opened.size != dimensions or not np.asarray(opened).any():
                        raise ValueError(f'Invalid ground truth: {target}')
                mask = str(target.relative_to(root))
            record = {
                'id': str(path.relative_to(root)),
                'image': str(path.relative_to(root)),
                'mask': mask,
                'label': int(defect != 'good'),
                'defect': defect,
                'official': official_split,
                'sha256': digest,
                'width': dimensions[0],
                'height': dimensions[1],
            }
            records.append(record)
            groups.setdefault(digest, []).append(record)
    if not records or not any(record['official'] == 'test' for record in records):
        raise ValueError('Empty dataset')
    for group in groups.values():
        if len({record['official'] for record in group}) > 1:
            raise ValueError('Duplicate image across official train/test')

    normal_hashes = sorted({record['sha256'] for record in records if record['official'] == 'train'})
    if len(normal_hashes) < 7:
        raise ValueError('At least seven unique normal training images are required')
    np.random.default_rng(seed).shuffle(normal_hashes)
    validation_count = max(1, round(len(normal_hashes) * VALIDATION_FRACTION))
    calibration_count = max(1, round(len(normal_hashes) * CALIBRATION_FRACTION))
    split_by_hash = {}
    for position, digest in enumerate(normal_hashes):
        if position < validation_count:
            split_by_hash[digest] = 'val'
        elif position < validation_count + calibration_count:
            split_by_hash[digest] = 'calibration'
        else:
            split_by_hash[digest] = 'train'
    for record in records:
        record['split'] = 'test' if record['official'] == 'test' else split_by_hash[record['sha256']]

    actual_counts = {
        'train_normal': sum(record['official'] == 'train' for record in records),
        'test_normal': sum(record['official'] == 'test' and record['label'] == 0 for record in records),
        'test_anomalous': sum(record['official'] == 'test' and record['label'] == 1 for record in records),
    }
    expected_counts = EXPECTED_COUNTS.get(category)
    payload = {
        'category': category,
        'split_seed': seed,
        'records': records,
        'audit': {
            'actual': actual_counts,
            'expected': expected_counts,
            'matches_paper_counts': actual_counts == expected_counts,
            'duplicate_groups': sum(len(group) > 1 for group in groups.values()),
        },
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(payload, indent=2))
    return payload


class MVTecDataset(Dataset):
    """Images and masks of one split, optionally with synthetic defects.

    - `generator`: synthesis method used on the training split. Each image is altered with
      probability `1 - normal_probability`; the random state depends on (seed, epoch, index),
      so every epoch sees new defects but a resumed run sees exactly the same ones.
    - `mixed_validation`: every image appears four times (normal, normal, copy-paste, texture).
      SEG-CP and SEG-TEX select checkpoints on this same bank, so neither is favoured.
    """

    def __init__(
        self,
        root,
        manifest,
        split,
        size=256,
        generator=None,
        seed=42,
        normal_probability=0.5,
        mixed_validation=False,
    ):
        self.root = Path(root)
        self.records = [record for record in manifest['records'] if record['split'] == split]
        if not self.records:
            raise ValueError(f'Empty split: {split}')
        if split in ('train', 'val', 'calibration') and any(record['label'] for record in self.records):
            raise ValueError('Real anomalies cannot enter development splits')
        if generator and split not in ('train', 'val'):
            raise ValueError('Synthesis is restricted to train/val')
        self.size = size
        self.generator = generator
        self.seed = seed
        self.normal_probability = normal_probability
        self.mixed_validation = mixed_validation
        self.epoch = 0

    def __len__(self):
        return len(self.records) * (4 if self.mixed_validation else 1)

    def __getitem__(self, index):
        record = self.records[index // 4 if self.mixed_validation else index]
        image = load_image(self.root / record['image'], self.size)
        mask = torch.zeros(1, self.size, self.size)
        if record['mask']:
            with Image.open(self.root / record['mask']) as opened:
                resized = opened.convert('L').resize((self.size, self.size), Image.Resampling.NEAREST)
            mask = torch.from_numpy((np.array(resized) > 0).astype(np.float32))[None]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
        method = self.generator
        altered = method and rng.random() >= self.normal_probability
        if self.mixed_validation:
            method = 'seg-cp' if index % 4 == 2 else 'seg-tex'
            altered = index % 4 >= 2
        if altered:
            image, mask, _ = synthesize(image, method, rng)
        return {
            'image': image,
            'mask': mask,
            'label': int(mask.any()) if altered else record['label'],
            'id': record['id'],
        }
