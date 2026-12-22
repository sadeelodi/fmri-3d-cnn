# fMRI Classification Using 3D CNNs

A volumetric fMRI classification pipeline using Nilearn,
PyTorch, and 3D Grad-CAM.

## Background

This project builds on my 2024 Regeneron ISEF research
conducted in collaboration with Beit Jala Hospital,
where I investigated the relationship between mental
health and brain activity in cancer patients.

This repository contains a parallel implementation of
the neuroimaging workflow using synthetic data.
The original study involved clinical data, which is
not publicly available due to patient confidentiality.
The implementation and results presented here are
separate from the original clinical study.

[Original ISEF Research Abstract](https://abstracts.societyforscience.org/Home/FullAbstract?ProjectId=25732)

## Methodology

- NIfTI image loading and preprocessing using NiBabel
  and Nilearn
- Temporal variability mapping and spatial normalization
- 3D convolutional neural network implemented in PyTorch
- Subject-disjoint training, validation and testing
- Logistic regression baseline
- Volumetric Grad-CAM for model interpretability

## Architecture

The model consists of three 3D convolutional blocks
with group normalization, ReLU activation, spatial
pooling and a fully connected classification layer.

The network is trained using cross-entropy loss and
the AdamW optimizer.

## Evaluation

The pipeline was evaluated using 48 synthetic fMRI
volumes containing spatially localized temporal signals.

![Evaluation](examples/evaluation.png)

## Grad-CAM

Gradient-weighted class activation mapping is used to
visualize spatial regions contributing to the model's
predictions.

![Grad-CAM](examples/gradcam.png)

The synthetic experiments demonstrate pipeline
functionality and should not be interpreted as evidence
of clinical performance.

## Installation

```bash
pip install -e .
```

## Usage

```bash
python -m fmri_cnn demo --work-dir runs/demo
```

## Testing

```bash
pip install pytest
python -m pytest -q
```