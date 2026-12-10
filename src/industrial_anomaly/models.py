"""The two network architectures and the segmentation loss.

Attribute names (encoder, decoder, bottleneck, output) are part of the checkpoint format:
renaming them would make the trained campaign checkpoints unloadable.
"""

import torch
import torch.nn.functional as F
from torch import nn

METHODS = ('ae', 'seg-cp', 'seg-tex')


def conv_block(in_channels, out_channels):
    """Two 3x3 convolutions with ReLU that keep the spatial size."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
    )


class Autoencoder(nn.Module):
    """Convolutional autoencoder without skip connections (baseline).

    Skip connections are left out on purpose: with them the network could copy defects straight
    to the output, and the reconstruction error would no longer highlight them.
    """

    def __init__(self, base_channels=16):
        super().__init__()
        encoder_channels = [3, base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        decoder_inputs = [base_channels * 8, base_channels * 4, base_channels * 2, base_channels]
        decoder_outputs = [base_channels * 4, base_channels * 2, base_channels, base_channels]
        self.encoder = nn.ModuleList(
            [
                conv_block(inputs, outputs)
                for inputs, outputs in zip(encoder_channels[:-1], encoder_channels[1:], strict=True)
            ]
        )
        self.decoder = nn.ModuleList(
            [conv_block(inputs, outputs) for inputs, outputs in zip(decoder_inputs, decoder_outputs, strict=True)]
        )
        self.output = nn.Conv2d(base_channels, 3, kernel_size=1)

    def forward(self, input_images):
        features = input_images
        for layer in self.encoder:
            features = F.max_pool2d(layer(features), kernel_size=2)
        for layer in self.decoder:
            features = layer(F.interpolate(features, scale_factor=2, mode='bilinear', align_corners=False))
        return self.output(features).sigmoid()


class UNet(nn.Module):
    """Four-level U-Net that outputs one logit per pixel (defect vs. normal)."""

    def __init__(self, base_channels=16):
        super().__init__()
        encoder_inputs = [3, base_channels, base_channels * 2, base_channels * 4]
        skip_channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        decoder_inputs = [base_channels * 16, base_channels * 8, base_channels * 4, base_channels * 2]
        self.encoder = nn.ModuleList(
            [conv_block(inputs, outputs) for inputs, outputs in zip(encoder_inputs, skip_channels, strict=True)]
        )
        self.bottleneck = conv_block(base_channels * 8, base_channels * 16)
        self.decoder = nn.ModuleList(
            [
                conv_block(inputs + skips, skips)
                for inputs, skips in zip(decoder_inputs, reversed(skip_channels), strict=True)
            ]
        )
        self.output = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, input_images):
        features = input_images
        skips = []
        for layer in self.encoder:
            features = layer(features)
            skips.append(features)
            features = F.max_pool2d(features, kernel_size=2)
        features = self.bottleneck(features)
        for layer, skip in zip(self.decoder, reversed(skips), strict=True):
            features = F.interpolate(features, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            features = layer(torch.cat([features, skip], dim=1))
        return self.output(features)


def build_model(config):
    """Autoencoder for `ae`; the same U-Net for both synthetic-defect methods."""
    if config['size'] < 16 or config['size'] % 16:
        raise ValueError('Image size must be a positive multiple of 16')
    if config['method'] not in METHODS:
        raise ValueError('Unknown method')
    model_class = Autoencoder if config['method'] == 'ae' else UNet
    return model_class(config.get('base_channels', 16))


def segmentation_loss(logits, masks):
    """Binary cross-entropy plus Dice loss.

    BCE alone is dominated by the many normal pixels, so Dice is added to reward overlap with the
    small defect regions. Dice is undefined for images without a defect, so it is only computed
    on images whose mask is not empty.
    """
    bce_loss = F.binary_cross_entropy_with_logits(logits, masks)
    has_defect = masks.flatten(1).sum(1) > 0
    if not has_defect.any():
        return bce_loss
    probabilities = logits[has_defect].sigmoid().flatten(1)
    targets = masks[has_defect].flatten(1)
    intersection = (probabilities * targets).sum(1)
    dice_loss = 1 - (2 * intersection + 1e-6) / (probabilities.sum(1) + targets.sum(1) + 1e-6)
    return bce_loss + dice_loss.mean()
