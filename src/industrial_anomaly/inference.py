"""Load a checkpoint and turn images into anomaly maps and image scores.

Calibration, evaluation and the campaign script all call `predict`, so the scores that set the
thresholds are computed exactly like the scores they are later compared with.
"""

import math

import torch

from .models import build_model

# The image score is the mean of the highest 1% of the anomaly map. The maximum alone reacts to
# a single noisy pixel; the mean over the whole map hides small defects.
TOP_FRACTION = 0.01


def load_checkpoint(path, device='cpu'):
    """Return the model in eval mode and the full checkpoint dictionary."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model(checkpoint['config']).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval(), checkpoint


@torch.inference_mode()
def predict(model, images, method):
    """Return `(anomaly_maps, image_scores)` for a batch of shape (N, 3, H, W).

    For the autoencoder the map is the per-pixel reconstruction error averaged over the colour
    channels; for the U-Net it is the predicted defect probability.
    """
    output = model(images)
    anomaly_maps = (images - output).abs().mean(1) if method == 'ae' else output.sigmoid()[:, 0]
    top_count = max(1, math.ceil(anomaly_maps.shape[-2] * anomaly_maps.shape[-1] * TOP_FRACTION))
    image_scores = anomaly_maps.flatten(1).topk(top_count, dim=1).values.mean(1)
    return anomaly_maps, image_scores
