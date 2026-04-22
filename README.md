# Simple Deep Learning Case Study

## Chosen Syllabus Topic
`Auto Encoders (CO: 4)` with support from `Curse of Dimensionality`.

## Project Title
**Denoising Autoencoder for Robust Learning in High-Dimensional Data**

## Problem Statement
As input dimension grows, many features become noisy or redundant. A plain classifier can struggle in this setting.

## Idea
Compare:
1. Baseline `MLP` trained directly on high-dimensional features.
2. `Denoising Autoencoder (DAE)` that compresses features into a latent space, then a small classifier trained on latent vectors.

## Novelty (Simple but Clear)
Instead of only adding Gaussian noise, the DAE uses **hybrid corruption**:
1. Gaussian noise
2. Random feature masking

This mimics real-world data corruption (sensor noise + missing values) and makes the case study a bit more original.

## Expected Outputs
After running, you get:
1. `results/metrics.csv`  
Accuracy for each dimension.
2. `results/accuracy_vs_dimension.png`  
Comparison curve: Baseline vs DAE pipeline.
3. `results/confusion_matrix_high_dim.png`  
Confusion matrices for the hardest (highest-dimensional) case.

## Quick Start
```bash
python -m pip install -r requirements.txt
python case_study_autoencoder_curse_dim.py
```

## How to Use in Your Paper
You can structure the case study as:
1. **Objective**: Test whether DAE reduces dimensionality-related performance loss.
2. **Method**: Synthetic binary classification at increasing dimensions (20, 100, 600).
3. **Models**: Baseline MLP vs DAE + latent classifier.
4. **Metrics**: Test accuracy and confusion matrix.
5. **Result**: Show `accuracy_vs_dimension.png` and explain trend.
6. **Conclusion**: DAE latent compression improves robustness in noisy high-dimensional settings.

## File Map
1. `case_study_autoencoder_curse_dim.py` - full experiment script.
2. `requirements.txt` - dependencies.
3. `results/` - generated outputs.
