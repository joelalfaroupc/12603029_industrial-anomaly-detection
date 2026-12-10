"""Synthetic defects for training the segmentation models.

Every generator returns the altered image together with a mask that marks exactly the pixels
that were changed, so the U-Net is never asked to segment a region that looks normal.
"""

import numpy as np
import torch
import torch.nn.functional as F

MAX_ATTEMPTS = 20
MIN_AREA_FRACTION, MAX_AREA_FRACTION = 0.01, 0.15
# A defect whose mean absolute change is below this value is almost invisible and would only
# teach the model to segment noise, so it is rejected and generated again.
MIN_VISIBLE_CHANGE = 0.01


def smooth_noise(rng, side, grid_size, channels=1):
    """Low-frequency noise: a coarse random grid upsampled to `side` x `side`."""
    noise = torch.from_numpy(rng.random((1, channels, grid_size, grid_size)).astype(np.float32))
    return F.interpolate(noise, (side, side), mode='bilinear', align_corners=False)[0]


def copy_paste_defect(image, area_fraction, rng):
    """Copy a rectangle of the image, change its brightness and contrast and paste it elsewhere."""
    _, height, width = image.shape
    aspect_ratio = float(rng.uniform(0.5, 2.0))
    patch_height = min(height - 1, max(1, round((area_fraction * height * width / aspect_ratio) ** 0.5)))
    patch_width = min(width - 1, max(1, round(patch_height * aspect_ratio)))
    source_y, destination_y = rng.integers(0, height - patch_height + 1, 2)
    source_x, destination_x = rng.integers(0, width - patch_width + 1, 2)
    patch = image[:, source_y : source_y + patch_height, source_x : source_x + patch_width].clone()
    gain, bias = float(rng.uniform(0.8, 1.2)), float(rng.uniform(-0.1, 0.1))
    patch = (patch * gain + bias).clamp(0, 1)

    mask = torch.zeros(1, height, width)
    mask[:, destination_y : destination_y + patch_height, destination_x : destination_x + patch_width] = 1
    altered = image.clone()
    altered[:, destination_y : destination_y + patch_height, destination_x : destination_x + patch_width] = patch
    metadata = {
        'source': [int(source_y), int(source_x)],
        'destination': [int(destination_y), int(destination_x)],
        'height': patch_height,
        'width': patch_width,
        'gain': gain,
        'bias': bias,
    }
    return altered, mask, metadata


def texture_defect(image, area_fraction, rng):
    """Alpha-blend a procedural texture into an irregular region.

    The region is the top `area_fraction` of a smooth random field, which gives blob-like shapes
    instead of rectangles. The texture mixes two noise scales so it has both coarse and fine detail.
    """
    channels, height, width = image.shape
    field = smooth_noise(rng, height, 4) + 0.5 * smooth_noise(rng, height, 8)
    pixel_count = max(1, round(area_fraction * height * width))
    mask = torch.zeros_like(field).flatten()
    mask[field.flatten().topk(pixel_count).indices] = 1
    mask = mask.reshape(1, height, width)

    texture = 0.5 * smooth_noise(rng, height, 8, channels) + 0.5 * smooth_noise(rng, height, 32, channels)
    texture = (texture * float(rng.uniform(0.7, 1.8)) + float(rng.uniform(-0.3, 0.3))).clamp(0, 1)
    alpha = float(rng.uniform(0.3, 0.8))
    altered = image * (1 - mask) + ((1 - alpha) * image + alpha * texture) * mask
    metadata = {'alpha': alpha, 'mask_grid_sizes': [4, 8], 'texture_grid_sizes': [8, 32]}
    return altered, mask, metadata


GENERATORS = {'seg-cp': copy_paste_defect, 'seg-tex': texture_defect}


def synthesize(image, method, rng):
    """Return `(altered_image, mask, metadata)` for a square image in [0, 1].

    The defect covers 1-15% of the image. The input tensor is never modified.
    """
    _, height, width = image.shape
    if height != width or height < 16:
        raise ValueError('Synthesis requires a square image >= 16px')
    if method not in GENERATORS:
        raise ValueError(f'Unknown synthesis method: {method}')
    for attempt in range(MAX_ATTEMPTS):
        area_fraction = float(rng.uniform(MIN_AREA_FRACTION, MAX_AREA_FRACTION))
        altered, mask, metadata = GENERATORS[method](image, area_fraction, rng)
        change = (altered - image).abs().mean(0, keepdim=True)
        if float((change * mask).sum() / mask.sum()) > MIN_VISIBLE_CHANGE:
            return altered, mask, {'area': float(mask.mean()), 'rejected': attempt, **metadata}
    raise RuntimeError(f'Could not generate a visible synthetic anomaly in {MAX_ATTEMPTS} attempts')
