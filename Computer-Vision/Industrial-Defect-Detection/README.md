# Industrial Surface Defect Detection

A deep learning computer vision project exploring pixel-level segmentation of industrial surface defects using a custom U-Net architecture implemented in PyTorch.

## Project Overview

The objective is to identify and localize defects on industrial surface images through semantic segmentation. Rather than predicting only whether an image contains a defect, the model predicts a pixel-level mask for each defect category.

The project covers annotation decoding, segmentation model development, defect-aware augmentation experiments, validation, post-processing, and generation of competition-format predictions.

## Problem Statement

Automated surface inspection is important in manufacturing quality control, where small or visually subtle defects can be difficult to identify consistently.

This project addresses a multi-class segmentation task with four defect categories:

- `defect_a`
- `defect_b`
- `defect_c`
- `defect_d`

The model receives a grayscale surface image and produces four corresponding defect probability maps.

## Dataset Information

- **Source:** [IIT Madras – Industrial Surface Defect Detection (Kaggle)]
- **Access:** Private competition; access is controlled by the competition host.
- **Input:** Grayscale industrial surface images.
- **Annotations:** Run-Length Encoded (RLE) segmentation masks stored in a CSV file.
- **Image dimensions used by the model:** `128 × 800` pixels.
- **Defect categories:** Four (`defect_a` through `defect_d`).

The implementation maps image identifiers to image files and decodes the RLE annotations into binary masks.

**Data usage:** This repository contains the author's original implementation and documentation, not the competition dataset. Competition images, annotations, test data, and other restricted assets are not redistributed. Refer to the competition rules and Kaggle terms before accessing or reusing competition resources.

## Methodology and Preprocessing

The implementation follows this workflow:

1. **Annotation processing:** Reads the annotation CSV, maps image identifiers to image paths, checks annotation/image availability, and decodes RLE masks.
2. **Train-validation split:** Uses an 80:20 split with stratification based on defect-presence combinations and a fixed random seed.
3. **Image preprocessing:** Loads images in grayscale, resizes them to `128 × 800` when required, converts pixel values to floating point, and scales them to `[0, 1]`.
4. **Mask preparation:** Builds four-channel binary masks, one channel per defect category.
5. **Augmentation experiments:** Includes horizontal and vertical flips, small rotations, scaling, translations, and mask-based Copy-Paste augmentation. The Copy-Paste procedure transfers annotated defect components into suitable regions of target images while updating the corresponding masks.
6. **Inference:** Loads a trained model checkpoint, generates class probabilities, applies class-specific post-processing, and encodes the resulting masks into RLE format for submission.

## Model Architecture and Algorithms

### Custom U-Net

The segmentation model is a custom U-Net implemented in PyTorch.

- Single-channel grayscale input.
- Four-channel output, corresponding to the four defect categories.
- Encoder-decoder structure with skip connections.
- Double-convolution blocks.
- Bilinear upsampling in the decoder, followed by convolution and skip-feature concatenation.
- Raw output logits, converted to probabilities using sigmoid during inference.
- Configured base channel width of 16.

### Augmentation and Class-Imbalance Experiments

The project explores defect-aware sampling and augmentation, with particular attention to less frequent defect categories. Its mask-based Copy-Paste procedure transfers annotated defect components rather than pasting rectangular image patches without regard to the segmentation masks.

### Post-processing

The evaluated inference configuration applies:

- Class-specific probability thresholds: `[0.80, 0.80, 0.75, 0.80]`
- Minimum connected-component areas: `[50, 50, 100, 50]` pixels
- 8-connected component analysis to remove small predicted regions.
- RLE encoding to generate the competition submission file.

These are the settings used for the recorded post-processed validation run; they are not claimed to be universally optimal.

## Evaluation Metrics and Results

The implementation evaluates segmentation using a competition-specific composite score and supporting metrics:

- **Foreground Dice:** Measures overlap on image-class pairs containing a ground-truth defect.
- **False Positive Score:** Evaluates false-positive predictions on image-class pairs with no ground-truth defect.
- **Empty Accuracy:** Measures how often the model correctly predicts no defect for empty image-class pairs.
- **Per-class Dice:** Shows performance differences across defect categories.

### Recorded Validation Results

The following values are recorded by the notebook's post-processed validation evaluation using the loaded checkpoint and frozen post-processing settings.

| Metric | Validation result |
|---|---:|
| Composite validation score | **0.5998** |
| Foreground Dice | 0.4508 |
| False Positive Score | 0.9968 |
| Empty Accuracy | 0.8495 |

### Per-Class Foreground Dice

| Defect category | Dice |
|---|---:|
| `defect_a` | 0.0913 |
| `defect_b` | 0.0000 |
| `defect_c` | 0.5158 |
| `defect_d` | 0.6049 |

**Observations:** Validation performance varies considerably across defect categories. The recorded run shows substantially weaker segmentation for `defect_a` and `defect_b` than for the other two categories. This makes class imbalance and class-specific generalization important areas for further investigation.

**Metric context:** These are validation results from the notebook, not a final public or private leaderboard score. The checkpoint metadata records epoch 8 and a checkpoint validation score of `0.5914`; the `0.5998` result is the subsequent validation evaluation with the frozen post-processing settings. These values refer to different evaluation stages.

## Technologies Used

- **Python**
- **PyTorch** – U-Net implementation and inference
- **OpenCV** – Image loading, resizing, geometric transformations, and connected-component analysis
- **NumPy** – Array and mask operations
- **Pandas** – Annotation and submission CSV handling
- **scikit-learn** – Stratified train-validation splitting
- **Matplotlib** – Visualization
- **tqdm** – Progress monitoring
- **Kaggle Notebooks** – Competition environment and submission workflow

## Repository Structure

```text
industrial-surface-defect-detection/
├── README.md
├── notebooks/
│   └── industrial_surface_defect_detection.ipynb
└── requirements.txt             # Optional: project dependencies
```

The notebook filename and folder structure above are suggested. Adjust them to match the files actually committed to this repository. Include only code and assets that you have the right to redistribute.

## Notebook

- **Implementation notebook:** [`notebooks/industrial_surface_defect_detection.ipynb`](./notebooks/industrial_surface_defect_detection.ipynb) — Original implementation covering data preparation, custom U-Net segmentation, augmentation experiments, validation, post-processing, and submission generation.

Update the relative path if you use a different notebook filename or repository structure.

## Competition

[IIT Madras – Industrial Surface Defect Detection]

The competition was hosted in a private Kaggle workspace. The link provides competition context; access to the competition data and workspace may be restricted to eligible participants.

## Limitations and Future Work

- Improve segmentation performance for underperforming defect categories, especially `defect_a` and `defect_b`.
- Investigate class-specific augmentation and sampling strategies.
- Compare alternative segmentation architectures and loss functions for imbalanced masks.
- Validate post-processing settings on a strictly held-out evaluation split.
- Document the complete training configuration and checkpoint provenance to improve reproducibility.

## Reproducibility and Usage

The notebook was developed in the competition environment and expects access to the competition data and the relevant trained checkpoint. These files are not included in this repository.

To reproduce the experiments, a user must have authorized access to the competition resources and configure the data and checkpoint paths for their environment. The repository should not be presented as directly runnable without those resources.

## Code Sharing and Licensing

The implementation in this repository was independently written by the author; it does not use competition-provided starter code. Any third-party libraries or materials remain subject to their respective licences and terms.

The competition's foundational rules state that publicly shared competition code must be shared on the relevant Kaggle competition discussion forum or notebooks and licensed under an Open Source Initiative-approved licence that does not restrict commercial use. Public sharing is also subject to third-party intellectual-property rights. See the [competition rules](./rules/industrial_surface_defect_detection_rules.md) before publishing or licensing the implementation.

Do not include competition data, private test information, or third-party material unless you have permission to redistribute it.
