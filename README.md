# Industrial Anomaly Detection Using Synthetic Defect Augmentation

**Course:** Applied Deep Learning  
**Student:** Joel Alfaro Sánchez  
**Matriculation Number:** 12603029

Sections 1–6 are the Assignment 1 proposal, left as submitted. Section 7 describes what was implemented for Assignment 2 and the results.

## 1. Project Overview

Detecting defects is an important part of quality control in industrial manufacturing. Deep learning can help automate this process, but training these models is challenging because defective products are often rare and collecting enough examples of every possible defect is difficult.

The goal of this project is to develop a model that can detect and locate defects in industrial images without needing real defective examples during training.

To achieve this, I plan to train a neural network using images of normal products and artificially generated defects. The main focus will be to investigate whether different ways of generating these artificial defects affect how well the model can detect real anomalies it has never seen before.

## 2. Project Type

**Bring Your Own Method**

I will use an existing public dataset and compare different deep learning approaches for anomaly detection.

The project will start with a simple convolutional autoencoder as a baseline. I will then implement a segmentation model trained with synthetic defects, taking inspiration from CutPaste [2] and DRAEM [3].

My proposed modification is to vary the size and blending of synthetic defects during training. I will test whether these changes improve detection and localization on real defects compared with a fixed augmentation setup, keeping the network architecture and training settings the same.

## 3. Dataset

I plan to use the [MVTec Anomaly Detection dataset (MVTec AD)](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) [1].

The dataset contains 5,354 images across 15 categories of industrial objects and textures. It provides images of normal products for training, as well as normal and defective images for testing. The defective images also include masks showing where the defects are located.

To keep the project manageable, I will initially focus on two categories:

- **Bottle:** To test the model on objects with a defined shape and structure.
- **Carpet:** To test the model on repetitive textures, where defects can be harder to distinguish.

Only normal images will be used to train the models. Artificial defects will be generated from these images, while the real defective images will be reserved for evaluation.

## 4. Proposed Approach

The project will be divided into two main stages.

**Baseline model**

First, I will train a convolutional autoencoder on normal images. The model will learn to reconstruct these images, and the differences between an input image and its reconstruction will be used to identify possible defects.

This will provide a baseline for evaluating the next approach.

**Synthetic anomaly detection**

Next, I will train a small U-Net-based segmentation model using artificially generated defects and their corresponding masks.

I plan to compare two ways of generating these defects:

- **CutPaste-based augmentation:** Copying small image patches and pasting them into different locations to create irregularities.
- **Texture-based augmentation:** Introducing changes in texture or appearance within randomly shaped regions.

Both approaches will use the same network architecture so that I can compare how the generated defects influence the results.

Finally, I will evaluate the models on real defects from MVTec AD and compare their ability to detect defective images and locate the affected regions.

## 5. Work Breakdown Structure

The following table shows my estimated time for each part of the project.

| Task | Description | Estimated Time |
|---|---|---:|
| Research and planning | Read related papers and define the approach | 8 h |
| Dataset preparation | Download, explore and preprocess the images | 6 h |
| Network design and implementation | Build the autoencoder, U-Net and synthetic defect generation methods | 17 h |
| Training and fine-tuning | Train the models and adjust hyperparameters | 13 h |
| Evaluation and experimentation | Compare the approaches and analyze the results | 10 h |
| Demo application | Build a simple application to upload images and visualize detected defects | 8 h |
| Final report | Write the methodology, results and conclusions | 6 h |
| Presentation | Prepare the slides and demonstrate the project | 4 h |
| **Total** | | **72 h** |

These estimates may change depending on the training time and the results of the initial experiments.

## 6. Scientific References

**[1] Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019).**  
*MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.*  
IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).

[Read paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html)

**[2] Li, C.-L., Sohn, K., Yoon, J., & Pfister, T. (2021).**  
*CutPaste: Self-Supervised Learning for Anomaly Detection and Localization.*  
IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR).

[Read paper](https://openaccess.thecvf.com/content/CVPR2021/html/Li_CutPaste_Self-Supervised_Learning_for_Anomaly_Detection_and_Localization_CVPR_2021_paper.html)

**[3] Zavrtanik, V., Kristan, M., & Skočaj, D. (2021).**  
*DRAEM — A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection.*  
IEEE/CVF International Conference on Computer Vision (ICCV).

[Read paper](https://openaccess.thecvf.com/content/ICCV2021/html/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.html)

---


## 7. Assignment 2: Implementation and Results

### 7.1 What was built

```mermaid
flowchart LR
    A["MVTec AD normal images<br/>(Bottle, Carpet)"] --> B["70/15/15 split<br/>train / val / calibration"]
    B --> C1["AE baseline<br/>reconstruction error"]
    B --> C2["SEG-CP<br/>copy-paste defects"]
    B --> C3["SEG-TEX<br/>texture defects"]
    C2 --> D["Same U-Net<br/>BCE + Dice loss"]
    C3 --> D
    C1 --> E["Thresholds from<br/>normal calibration images"]
    D --> E
    E --> F["Evaluate all 18 models on the<br/>official test split"]
```

- **AE:** convolutional autoencoder trained on normal images. The anomaly map is the reconstruction error.
- **SEG-CP:** U-Net trained to segment copy-paste defects (a rectangle of the image, with changed brightness and contrast, pasted elsewhere).
- **SEG-TEX:** the same U-Net, trained on irregular regions blended with a procedural texture (alpha 0.3–0.8).

Both generators sample a target defect area between 1% and 15% of the image. The image score is the mean of the top 1% of the anomaly map. Real defective images are reserved for the final evaluation. Thresholds come from normal images (95th percentile of image scores, 99.5th percentile of pixel values on the calibration split).

I trained each method on both categories with three seeds for 100 epochs per run on a Tesla T4 in Google Colab. I fixed all checkpoints and thresholds before evaluating the 18 models on the official test split. More detail is in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

The pilots suggested about nine GPU hours for 18 runs. I used that budget to repeat each configuration with seeds 42, 43 and 44 on the same split. This let me check whether the comparison held across different initializations, training orders and synthetic samples. A single run could give a very different impression of Carpet performance. The comparison between generators changes several factors at once, so the effect of varying size or blending alone remains an open question from Assignment 1.

### 7.2 Error metric, target and achieved value

I use two primary metrics:

- **Image AUROC** for detection: how well the image score separates defective from normal images, independent of any threshold.
- **Pixel AP** (average precision) for localization. Defects cover only 5.8% of Bottle pixels and 1.6% of Carpet pixels. Even a small false-positive rate over the remaining pixels can produce many false alarms. AP reflects how precise the flagged pixels are as recall increases.

Image AP, image F1, pixel AUROC, mask IoU and Dice are secondary metrics. IoU and Dice are averaged over defective images only. The [calibrated threshold analysis](docs/EXPERIMENTS.md#4-false-alarms-at-the-calibrated-thresholds) also measures errors on normal images.

The targets were set before the full campaign. For each metric, the table shows the method with the highest mean in that category and reports the mean ± sample standard deviation across three seeds. The Bottle baseline comparison shows the differences in means between SEG-CP and AE.

| Category | Metric | Target | Achieved | Met |
|---|---|---:|---:|:---:|
| Bottle | Image AUROC | ≥ 0.85 | 0.930 ± 0.043 (SEG-CP) | Yes |
| Bottle | Pixel AP | ≥ 0.30 | 0.330 ± 0.059 (SEG-CP) | Yes |
| Bottle | Beat AE baseline (both primary metrics) | > 0 | +0.094 image AUROC, +0.120 pixel AP | Yes |
| Carpet | Image AUROC | ≥ 0.70 | 0.519 ± 0.274 (SEG-TEX) | No |
| Carpet | Pixel AUROC *(secondary)* | ≥ 0.80 | 0.899 ± 0.093 (SEG-TEX) | Yes |
| Carpet | Pixel AP | ≥ 0.25 | 0.372 ± 0.270 (SEG-TEX) | Yes |

Results by method ([individual runs](campaign-v1/results.csv))

| Category | Method | Image AUROC | Image AP | Image F1 | Pixel AUROC | Pixel AP | Mask IoU | Mask Dice |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bottle | AE | 0.836 ± 0.032 | 0.952 ± 0.010 | 0.841 ± 0.032 | 0.802 ± 0.008 | 0.210 ± 0.013 | 0.105 ± 0.005 | 0.179 ± 0.009 |
| Bottle | SEG-CP | **0.930 ± 0.043** | **0.979 ± 0.012** | **0.897 ± 0.025** | **0.820 ± 0.041** | **0.330 ± 0.059** | **0.239 ± 0.043** | **0.359 ± 0.053** |
| Bottle | SEG-TEX | 0.580 ± 0.157 | 0.828 ± 0.090 | 0.638 ± 0.061 | 0.492 ± 0.050 | 0.201 ± 0.094 | 0.111 ± 0.058 | 0.155 ± 0.076 |
| Carpet | AE | 0.339 ± 0.045 | 0.689 ± 0.021 | 0.307 ± 0.032 | 0.540 ± 0.029 | 0.022 ± 0.005 | 0.019 ± 0.009 | 0.037 ± 0.017 |
| Carpet | SEG-CP | 0.475 ± 0.153 | 0.793 ± 0.073 | 0.680 ± 0.027 | 0.858 ± 0.031 | 0.313 ± 0.112 | 0.229 ± 0.062 | 0.323 ± 0.083 |
| Carpet | SEG-TEX | 0.519 ± 0.274 | 0.803 ± 0.156 | 0.786 ± 0.017 | 0.899 ± 0.093 | 0.372 ± 0.270 | 0.234 ± 0.117 | 0.338 ± 0.155 |

### 7.3 What the results show

Defective images are the majority in both test sets (63/83 Bottle and 89/117 Carpet). This gives a constant score an image AP of about 0.76. Flagging every image as defective gives an F1 of 0.863 on Bottle and 0.864 on Carpet, with zero specificity. F1 ignores true negatives, so I also checked how many normal images triggered an alarm at the original thresholds.

- **Bottle.** SEG-CP beats AE on both primary metrics in all three seeds. It detects 83.6% of defective images on average and flags only 2, 2 and 1 of the 20 normal images. SEG-TEX has near-chance pixel AUROC (0.492).
- **Carpet.** SEG-TEX meets the mean pixel AP target, but pixel AP ranges from 0.060 to 0.542. Its mean image AUROC (0.519) misses the 0.70 target. It detects 80.9% of defective images while flagging 79.8% of normal images. Even its F1 of 0.786 falls below the all-positive baseline. Both U-Nets achieve mean pixel AP above the 1.6% prevalence baseline, but neither reliably distinguishes normal from defective images.
- **Possible source of false alarms.** On normal Carpet images, SEG-CP responds 6.4–14.6 times as strongly in the brighter bottom-left quadrant as in the top-right. The [error analysis](notebooks/03_evaluation_and_error_analysis.ipynb) suggests sensitivity to lighting. In Assignment 3, I plan to test whether illumination augmentation reduces these false alarms, separately from the [size and blending ablations](docs/EXPERIMENTS.md#6-future-work).

### 7.4 Checking for over- and underfitting

Each run selects the checkpoint with the lowest validation loss. The [epoch histories](campaign-v1/records/history.csv) show how the losses evolved.

- **AE** trains and validates on normal images. Its six validation minima occur at epochs 98–100, with little evidence of sustained overfitting. Low reconstruction loss on normal images does not guarantee defect detection. On Carpet, image AUROC is only 0.339.
- **SEG-CP** finishes with validation loss above training loss on Bottle and below it on Carpet for all three seeds. Both U-Nets train on one defect generator and validate on a fixed mix of both generators and normal images. The gap alone cannot establish overfitting or underfitting.
- **SEG-TEX** reaches its validation minimum at epochs 19–90. On Carpet, seed 42 keeps improving on training data while validation stalls, consistent with overfitting. For seed 44, both losses rise sharply near the end, suggesting training instability. The [loss analysis](docs/EXPERIMENTS.md#5-learning-curves-and-error-analysis) gives the values.

### 7.5 How to run

**Requirements:** Python ≥ 3.10. Tested with Python 3.13 (Google Colab, Tesla T4), 3.12 (GitHub Actions CI) and 3.14 (local CPU).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e '.[dev]'
```

**Inspect the results without training.** Open [notebook 03](notebooks/03_evaluation_and_error_analysis.ipynb) for the tables and saved figures. The [campaign records](campaign-v1/records/) include the splits, scores, thresholds and losses. See [how to check the results](docs/EXPERIMENTS.md#7-reproducing-the-analysis).

**Data for training:** download MVTec AD from the [official page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) (license CC BY-NC-SA 4.0) and extract the `bottle` and `carpet` folders into `data/mvtec/`. The images and trained weights are excluded from Git.

**One model** (Bottle, SEG-CP, seed 42):

```bash
industrial-anomaly prepare --root data/mvtec --category bottle --output artifacts/manifests/bottle.json
industrial-anomaly train --root data/mvtec --manifest artifacts/manifests/bottle.json \
    --config configs/seg-cp_bottle.yaml --output artifacts/runs/seg-cp_bottle_s42
industrial-anomaly calibrate --root data/mvtec --manifest artifacts/manifests/bottle.json \
    --checkpoint artifacts/runs/seg-cp_bottle_s42/best.pt --output artifacts/runs/seg-cp_bottle_s42/thresholds.json
industrial-anomaly evaluate --root data/mvtec --manifest artifacts/manifests/bottle.json \
    --checkpoint artifacts/runs/seg-cp_bottle_s42/best.pt --thresholds artifacts/runs/seg-cp_bottle_s42/thresholds.json \
    --output artifacts/runs/seg-cp_bottle_s42/evaluation
```

An interrupted training run continues with `--resume`.

**Full campaign** (all 18 runs; about nine hours on a Tesla T4), using the original split manifests and a separate output directory:

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/run_campaign.py \
    --root data/mvtec --manifests campaign-v1/records/manifests --output artifacts/campaign-replay
```

The notebooks cover the workflow: `01` builds the splits and shows the synthetic defects, `02` runs the pilots and the campaign, and `03` contains the result tables and the error analysis.

**Tests and code style** (the CI runs both on every push):

```bash
pytest -q
ruff check . && ruff format --check .
```

The 11 tests cover the split and leakage checks, the synthetic defects, the loss and metrics, and a short CPU training run of all three models including calibration, evaluation and resuming from a checkpoint.

### 7.6 Time spent and Assignment 3 estimates

| Task | Original estimate | Spent through Assignment 2 | Assignment 3 estimate |
|---|---:|---:|---:|
| Research and planning | 8 h | 8 h | — |
| Dataset preparation | 6 h | 5 h | — |
| Network design and implementation | 17 h | 18 h | — |
| Training and fine-tuning | 13 h | 15 h | — |
| Evaluation and experimentation | 10 h | 12 h | — |
| **Through Assignment 2** | **54 h** | **58 h** | **—** |
| Demo application | 8 h | — | 8 h |
| SEG-TEX ablation of patch area and blending strength | — | — | 5 h |
| SEG-CP illumination augmentation on Carpet | — | — | 3 h |
| Final report | 6 h | — | 6 h |
| Presentation | 4 h | — | 4 h |
| **Assignment 3 core tasks** | **18 h** | **—** | **26 h** |
| Optional experiment with rotated copy-paste patches | — | — | 2 h |
| Optional experiment with a pretrained backbone | — | — | 4 h |
| **Total including optional experiments** | **72 h** | **58 h** | **32 h** |

Including both optional experiments, I estimate **90 hours in total** (58 spent through Assignment 2 and 32 planned for Assignment 3). This is 18 hours above the original 72-hour estimate. The core tasks alone would bring the total to 84 hours.

The hours estimated for the [additional experiments](docs/EXPERIMENTS.md#6-future-work) include implementation, testing and analysis. I would budget another **13 GPU hours** for the two core experiments on a Tesla T4, separate from hands-on time. This assumes I can reuse the existing baselines and run three new SEG-TEX configurations on both categories plus one new SEG-CP configuration on Carpet, each with three seeds and 100 epochs.
