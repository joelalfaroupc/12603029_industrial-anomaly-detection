"""Train one model and checkpoint it after every epoch so an interrupted run can be resumed."""

import hashlib
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import MVTecDataset
from .models import build_model, segmentation_loss

# The validation bank uses its own fixed seed so that every method and training seed is compared
# on exactly the same synthetic defects.
VALIDATION_SEED = 2026


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def fingerprint(manifest):
    """Hash of the manifest; checkpoints and thresholds store it to detect a changed split."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def source_hash():
    """Hash of the package source, so a run is never resumed with different code."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def atomic_save(payload, path):
    """Write to a temporary file first, so a disconnection never leaves a corrupt checkpoint."""
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


def git_revision():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 'unknown'


def train(root, manifest, config, output, resume=False, device=None):
    """Train the model described by `config` and return the per-epoch loss history.

    `best.pt` keeps the epoch with the lowest validation loss and `last.pt` the latest epoch.
    With `resume=True` training continues from `last.pt`, including all random number
    generator states, and produces the same weights as an uninterrupted run.
    """
    if config['category'] != manifest['category']:
        raise ValueError('Config/manifest category mismatch')
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    last_checkpoint = output / 'last.pt'
    if last_checkpoint.exists() and not resume:
        raise ValueError('Run exists: use --resume or another output directory')
    seed_all(config['seed'])
    model = build_model(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    method = config['method']
    workers = config.get('workers', 0)
    training_set = MVTecDataset(
        root,
        manifest,
        'train',
        size=config['size'],
        seed=config['seed'],
        generator=None if method == 'ae' else method,
        normal_probability=config.get('normal_probability', 0.5),
    )
    validation_set = MVTecDataset(
        root, manifest, 'val', size=config['size'], seed=VALIDATION_SEED, mixed_validation=method != 'ae'
    )
    validation_loader = DataLoader(validation_set, batch_size=config['batch_size'], shuffle=False, num_workers=workers)

    start_epoch, best_loss = 0, float('inf')
    history = []
    if resume:
        checkpoint = torch.load(last_checkpoint, map_location='cpu', weights_only=False)
        if (
            checkpoint['config'] != config
            or checkpoint['manifest_hash'] != fingerprint(manifest)
            or checkpoint['environment']['source_sha256'] != source_hash()
        ):
            raise ValueError('Resume requires exactly the same config, manifest and package source')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch, best_loss = checkpoint['epoch'] + 1, checkpoint['best']
        random.setstate(checkpoint['rng_python'])
        np.random.set_state(checkpoint['rng_numpy'])
        torch.set_rng_state(checkpoint['rng_torch'])
        if device.startswith('cuda') and checkpoint['rng_cuda'] is not None:
            torch.cuda.set_rng_state_all(checkpoint['rng_cuda'])
        history = checkpoint['history']

    environment = {
        'python': platform.python_version(),
        'torch': str(torch.__version__),
        'numpy': np.__version__,
        'device': device,
        'git': git_revision(),
        'source_sha256': source_hash(),
        'cuda': torch.version.cuda,
        'gpu': torch.cuda.get_device_name() if device.startswith('cuda') else None,
    }
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    (output / 'environment.json').write_text(json.dumps(environment, indent=2))

    for epoch in range(start_epoch, config['epochs']):
        started = time.perf_counter()
        training_set.epoch = epoch
        # A per-epoch generator makes the shuffling order reproducible after a resume.
        shuffle_generator = torch.Generator().manual_seed(config['seed'] + epoch)
        training_loader = DataLoader(
            training_set,
            batch_size=config['batch_size'],
            shuffle=True,
            generator=shuffle_generator,
            num_workers=workers,
        )
        epoch_losses = []
        for is_training, loader in ((True, training_loader), (False, validation_loader)):
            model.train(is_training)
            loss_sum, image_count = 0.0, 0
            with torch.set_grad_enabled(is_training):
                for batch in loader:
                    images, masks = batch['image'].to(device), batch['mask'].to(device)
                    prediction = model(images)
                    if method == 'ae':
                        loss = F.mse_loss(prediction, images)
                    else:
                        loss = segmentation_loss(prediction, masks)
                    if not torch.isfinite(loss):
                        raise RuntimeError('Non-finite loss')
                    if is_training:
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        optimizer.step()
                    loss_sum += loss.item() * len(images)
                    image_count += len(images)
            epoch_losses.append(loss_sum / image_count)
        training_loss, validation_loss = epoch_losses
        improved = validation_loss < best_loss
        best_loss = min(best_loss, validation_loss)
        history.append(
            {
                'epoch': epoch + 1,
                'train_loss': training_loss,
                'val_loss': validation_loss,
                'seconds': time.perf_counter() - started,
            }
        )
        payload = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'best': best_loss,
            'config': config,
            'manifest_hash': fingerprint(manifest),
            'history': history,
            'rng_python': random.getstate(),
            'rng_numpy': np.random.get_state(),
            'rng_torch': torch.get_rng_state(),
            'rng_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'environment': environment,
        }
        if improved:
            atomic_save(payload, output / 'best.pt')
        atomic_save(payload, last_checkpoint)
        (output / 'history.json').write_text(json.dumps(history, indent=2))
    return history
