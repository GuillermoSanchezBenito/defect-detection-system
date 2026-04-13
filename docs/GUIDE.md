# Technical Guide & Usage

This document provides a detailed walkthrough of the system's components, configuration, and advanced usage patterns.

## 1. Centralized Configuration (`src/config.py`)

All project-wide settings are consolidated in `src/config.py`. This includes:
- **Model Selection**: Switch between `resnet34` and `efficientnet_b0`.
- **Hyperparameters**: Adjust epochs, batch sizes, and learning rates.
- **Paths**: The project automatically calculates root, data, and model directories relative to its location.

## 2. Dataset Management

The system expects data in the `data/raw/` directory, divided into `train` and `test` sets, each with `ok_front` and `def_front` subdirectories.

- **Real Dataset**: You can download the industrial dataset from Kaggle using the Kaggle API. Ensure your `kaggle.json` is correctly placed in your home directory's `.kaggle` folder.
- **Synthetic Mode**: If Kaggle credentials are not found, `scripts/download_data.py` will automatically generate a set of dummy images to allow for local testing of the full pipeline.

## 3. Training Loop

The `scripts/train.py` script implements a standard PyTorch training loop with the following features:
- **Early Stopping**: Monitors validation loss and stops if performance plateaus.
- **Checkpointing**: Automatically saves the best model weights to `models/best_model.pth`.
- **LR Scheduling**: Uses `ReduceLROnPlateau` to dynamically adjust the learning rate during training.

```bash
python scripts/train.py
```

## 4. Evaluation Metrics

Run `scripts/evaluate.py` to generate complete metrics on the test set. It provides:
- Accuracy, Precision, Recall, and F1 Score (Macro averaged).
- Per-class classification report (Defective vs. OK).

## 5. Inference & Explainability

The `DefectDetector` class in `src/inference.py` is the main interface for performing predictions. It uses Grad-CAM (Gradient-weighted Class Activation Mapping) to generate heatmaps.

- **How it works**: Grad-CAM captures the gradients of the target class into the final convolutional layer to produce a localization map highlighting the regions that motivated the classification.
- **API Integration**: Predictive results can include these heatmaps as base64-encoded JPEGs when the `return_heatmap` flag is set.

## 6. Docker Deployment

The `Dockerfile` uses a multi-stage build process to optimize the final image size:
- **Stage 1 (Builder)**: Installs heavy dependencies like PyTorch and NumPy.
- **Stage 2 (Runtime)**: Copies only the necessary package binaries and source code onto a slim Python image.

Build command:
```bash
docker build -t casting-defect-detector .
```

Run command:
```bash
docker run -p 8000:8000 -v $(pwd)/models:/app/models casting-defect-detector
```

## 7. Troubleshooting

- **Memory Issues**: If you encounter CUDA Out-of-Memory (OOM) errors, decrease the `BATCH_SIZE` in `src/config.py`.
- **Missing Checkpoint**: Ensure the model has been trained before running the API or evaluation, as the system expects `models/best_model.pth` to exist.
- **Test Failures**: Use `pytest tests/ -v` to diagnose issues between the model logic and the API layer.
