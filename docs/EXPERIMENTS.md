# Experimental protocol and results

## 1. Setup

The only source images used for training are normal MVTec AD images of **Bottle** (an object) and **Carpet** (a repetitive texture).

- **AE:** convolutional autoencoder without skip connections, trained with MSE. The anomaly map is the absolute reconstruction error averaged over the color channels.
- **SEG-CP:** U-Net trained with BCE + Dice loss to segment copy-paste defects.
- **SEG-TEX:** the same U-Net and loss, trained on regions blended with a procedural texture.

All models use 256×256 images, 16 base channels, batch size 8, Adam with learning rate 0.001 and 100 epochs. During training, each image gets a synthetic defect with probability 0.5 for `SEG-CP` and `SEG-TEX`, while `AE` trains and validates on normal images only.

Protocol:

- **Split:** the normal training images are split 70/15/15 into train, validation and calibration (split seed 2026). Images are grouped by a SHA-256 hash of their decoded pixels, so duplicates cannot end up in two splits. Bottle has 147/31/31 normal images and 83 test images; Carpet has 196/42/42 and 117.
- **Validation bank:** `AE` validates on normal images only. For `SEG-CP` and `SEG-TEX`, each validation image appears four times (twice unchanged, once with a copy-paste defect and once with a texture defect). Both generators contribute the same number of examples.
- **Image score:** mean of the highest 1% of the anomaly map (656 pixels at 256×256).
- **Thresholds:** 95th percentile of the image scores and 99.5th percentile of the pixel values on the normal calibration images.
- **Test:** I fixed all checkpoints and thresholds before evaluating the 18 models on the official test split. No defect mask was lost when resizing to 256×256.

## 2. Five-epoch pilots

I ran one pilot per method and category (seed 42, Tesla T4, PyTorch 2.14) to estimate runtime and check that the loss decreased.

| Category | Method | Seconds per epoch | Best validation loss |
|---|---|---:|---:|
| Bottle | AE | 8.45 | 0.003981 |
| Bottle | SEG-CP | 15.16 | 1.113870 |
| Bottle | SEG-TEX | 15.03 | 1.137351 |
| Carpet | AE | 16.20 | 0.012753 |
| Carpet | SEG-CP | 27.98 | 1.120725 |
| Carpet | SEG-TEX | 27.92 | 0.755357 |

The pilots projected 9.2 GPU hours for 18 runs of 100 epochs. Training took 9.1 hours.

**Why three seeds?** Within that budget, I prioritized checking whether the comparison with AE held across initializations, batch orders and synthetic samples. Adding the fixed-parameter controls from Assignment 1 would have left fewer repeats per configuration. Comparing SEG-CP with SEG-TEX changes both patch geometry and appearance, so it cannot isolate the effect of sampling a parameter. Section 6 describes how to test that separately.

## 3. Results (`campaign-v1`)

The table reports mean ± sample standard deviation over seeds 42, 43 and 44. The split stays fixed, so the spread measures training variability on the same test images. The individual runs are in [`campaign-v1/results.csv`](../campaign-v1/results.csv).

| Category | Method | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Mask IoU | Mask Dice |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bottle | AE | 0.836 ± 0.032 | 0.952 ± 0.010 | 0.841 ± 0.032 | 0.802 ± 0.008 | 0.210 ± 0.013 | 0.105 ± 0.005 | 0.179 ± 0.009 |
| Bottle | SEG-CP | **0.930 ± 0.043** | **0.979 ± 0.012** | **0.897 ± 0.025** | **0.820 ± 0.041** | **0.330 ± 0.059** | **0.239 ± 0.043** | **0.359 ± 0.053** |
| Bottle | SEG-TEX | 0.580 ± 0.157 | 0.828 ± 0.090 | 0.638 ± 0.061 | 0.492 ± 0.050 | 0.201 ± 0.094 | 0.111 ± 0.058 | 0.155 ± 0.076 |
| Carpet | AE | 0.339 ± 0.045 | 0.689 ± 0.021 | 0.307 ± 0.032 | 0.540 ± 0.029 | 0.022 ± 0.005 | 0.019 ± 0.009 | 0.037 ± 0.017 |
| Carpet | SEG-CP | 0.475 ± 0.153 | 0.793 ± 0.073 | 0.680 ± 0.027 | 0.858 ± 0.031 | 0.313 ± 0.112 | 0.229 ± 0.062 | 0.323 ± 0.083 |
| Carpet | SEG-TEX | 0.519 ± 0.274 | 0.803 ± 0.156 | 0.786 ± 0.017 | 0.899 ± 0.093 | 0.372 ± 0.270 | 0.234 ± 0.117 | 0.338 ± 0.155 |

`campaign-v1/summary.json` averages the two categories within each seed before taking the mean and standard deviation over seeds, so its numbers are not per category.

Inference takes 6–10 ms per 256×256 image on the Tesla T4 (median over 30 repeats, without image loading; `inference-timing.json` in each run).

## 4. False alarms at the calibrated thresholds

Defective images are the positive class. They account for 63/83 Bottle images and 89/117 Carpet images. A constant score therefore gives image AP of 0.759 and 0.761 respectively. Flagging every image gives F1 of 0.863 and 0.864 with zero specificity. F1 ignores true negatives, which makes the cost of false alarms easy to miss here.

An image triggers an alarm when its score reaches or exceeds the run's calibrated image threshold. FP counts are out of 20 normal Bottle images or 28 normal Carpet images, in seed order 42/43/44. Percentages are means of the three per-seed rates.

| Category | Method | FP images | Precision | Recall | Specificity | Image FPR | Normal pixel FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| Bottle | AE | 1/4/8 | 92.47% | 77.78% | 78.33% | 21.67% | 0.84% |
| Bottle | SEG-CP | 2/2/1 | 96.96% | 83.60% | 91.67% | 8.33% | 0.53% |
| Bottle | SEG-TEX | 10/2/10 | 82.55% | 52.38% | 63.33% | 36.67% | 1.19% |
| Carpet | AE | 12/12/12 | 60.29% | 20.60% | 57.14% | 42.86% | 1.38% |
| Carpet | SEG-CP | 27/11/16 | 76.00% | 61.80% | 35.71% | 64.29% | 6.03% |
| Carpet | SEG-TEX | 28/19/20 | 76.47% | 80.90% | 20.24% | 79.76% | 13.60% |

Precision is the fraction of alarms that identify defective images. Recall is the fraction of defective images detected. Specificity is the fraction of normal images correctly accepted. Image FPR equals 1 − specificity. Normal pixel FPR is the proportion of pixels in normal images whose anomaly score reaches or exceeds the calibrated pixel threshold. The calibration percentiles target roughly 5% image FPR and 0.5% pixel FPR on calibration data. Test rates can differ substantially, especially with just 31 or 42 calibration images.

**Bottle.** SEG-CP beats AE on image AUROC and pixel AP in all three seeds. It also triggers fewer false alarms on average while detecting more defective images.

**Carpet.** SEG-TEX flags almost the same fraction of defective and normal images (80.90% and 79.76%). Its precision barely exceeds the 76.1% defect prevalence. Image AUROC varied considerably across seeds (0.203, 0.679 and 0.675), making the mean of 0.519 sensitive to the choice of seeds.

At pixel level the imbalance reverses. Only 5.8% of Bottle pixels and 1.6% of Carpet pixels are defective. Pixel AP shows how precision changes with recall when even a small fraction of normal pixels can generate many false positives. On Carpet, SEG-TEX exceeds the 0.25 pixel AP target on average, but the individual values are 0.060, 0.542 and 0.513. Mask IoU and Dice average over defective images only, so they omit the false alarms on normal images shown above.

## 5. Learning curves and error analysis

Each checkpoint was selected at minimum validation loss. The final epoch helps diagnose training dynamics even when an earlier checkpoint was evaluated.

- **AE** reaches its lowest validation loss at epochs 98–100 across the six runs. There is little evidence of sustained overfitting on normal images. The poor Carpet image AUROC (0.339) shows that reconstructing normal images accurately does not ensure that defects receive higher scores.
- **SEG-CP** ends with validation loss above training loss for all Bottle seeds and below it for all Carpet seeds (validation 0.441–0.526, training 0.493–0.665). Each U-Net trains on one generator, while validation mixes both generators with unchanged images. The sign of this gap alone cannot diagnose overfitting or underfitting.
- **SEG-TEX** reaches minimum validation loss between epochs 19 and 90. On Carpet, seed 42 peaks in validation performance at epoch 19. Comparing epochs 21–30 with 91–100, mean training loss falls from 0.181 to 0.036 while validation loss stays near 0.77 (0.770 to 0.778). This is consistent with overfitting to the training task. For seed 44, training and validation losses both rise from 0.048 and 0.506 at epoch 65 to 1.132 and 1.167 at epoch 100, suggesting instability.

[Notebook 03](../notebooks/03_evaluation_and_error_analysis.ipynb) examines the 28 normal Carpet images. For SEG-CP, the largest fraction of pixels above an exploratory cutoff of 0.5 on any one image was 43%, 18% and 19% across seeds. Section 4 uses each run's calibrated threshold instead.

SEG-CP's mean response in the brighter bottom-left quadrant was 6.4–14.6 times the top-right response, compared with about 1.1 for AE. Across the normal images, the pixel-level Pearson correlation with brightness smoothed over a 31×31 window was +0.38 to +0.45 for SEG-CP and +0.05 to +0.06 for AE. Copy-paste changes patch brightness and contrast, so the network may have learned to flag lighting gradients. These correlations cannot establish the cause.

## 6. Future work

For Assignment 3, I plan to prioritize the first two experiments.

- **Fixed versus sampled parameters.** On Bottle and Carpet, I will compare all four combinations of fixed or sampled defect area and blending strength in SEG-TEX. I will choose the fixed values in advance. The sampled ranges will remain 1–15% of the image for target area and 0.3–0.8 for alpha. Using the same seeds, splits, architecture, training budget and calibration procedure will help isolate each parameter's effect and show whether the two interact.
- **Illumination augmentation.** On Carpet, I will compare the original SEG-CP model with one trained on normal images with smooth lighting variations applied before defect synthesis. I will keep the copy-paste generator unchanged and check whether false positive rates on normal images fall at both the image and pixel levels while recall and pixel AP remain stable.
- **Optional experiments.** If time permits, I will test whether rotating copy-paste patches improves detection by adding more varied defects. In a separate experiment, I will try a pretrained backbone to see whether its features improve detection.

The illumination experiment was motivated by errors on the Carpet test set. Reusing that split would give an exploratory comparison. Confirming that any improvement generalizes would require independent test data.

## 7. Reproducing the analysis

The [campaign records](../campaign-v1/records/) contain the original split manifests, run configurations in `protocol.json`, software and hardware details in `environment.json`, and hashes of checkpoints and threshold files in `frozen-models.json`. The source and campaign runner hashes identify the versions used in the original Colab experiments. Both have since changed, so the current code will produce different hashes.

1. Group [image scores](../campaign-v1/records/image_scores.csv) by method, category and seed. Use label 1 for defective images. Compute image AUROC and AP from the continuous scores.
2. Match each group to its row in [operating points](../campaign-v1/records/operating_points.csv). Compare each score with `image_threshold` using `>=`. Count TP, FP, TN and FN and calculate F1 as `2 TP / (2 TP + FP + FN)`. Average each rate across seeds after computing it per run.
3. For the learning curves, group [history.csv](../campaign-v1/records/history.csv) by the same keys and find the epoch with the lowest `val_loss` in each group.

These checks need no training or image downloads. Recomputing pixel metrics and spatial errors requires the original prediction maps and masks, which are excluded from Git. The brightness analysis also needs the Carpet images.
