# Casting Defect Detection System

An end-to-end deep learning pipeline for quality control in manufacturing. This system classifies metal casting parts as either "defective" or "OK" using transfer learning (ResNet-34 or EfficientNet-B0), provides explainable predictions via Grad-CAM heatmaps, and serves them through a containerized FastAPI endpoint.

## Project Structure

- `src/`: Core logic (datasets, model architectures, inference engines).
- `scripts/`: Training, evaluation, and data management scripts.
- `api/`: FastAPI implementation and Pydantic schemas.
- `tests/`: Integration and unit tests for models and endpoints.
- `data/`: Local storage for training and test datasets (ignored by git).
- `models/`: Checkpoints for the best performing weights (ignored by git).

## Getting Started

### 1. Environment Setup
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare Data
The project includes a utility to either download the real dataset from Kaggle or generate a synthetic one for testing:
```bash
python scripts/download_data.py
```

### 3. Model Training
Configuration is centralized in `src/config.py`. You can adjust hyperparameters and model selection there before running the training script:
```bash
python scripts/train.py
```

### 4. Running the API
Start the FastAPI server to serve predictions:
```bash
uvicorn src.api.main:app --reload
```
The interactive documentation will be available at [http://localhost:8000/docs](http://localhost:8000/docs).

## Architecture & Features

### Transfer Learning
The system supports both `ResNet-34` (balanced speed/accuracy) and `EfficientNet-B0` (high efficiency). Switching models is as simple as updating the `MODEL_NAME` in `src/config.py`.

### Explainability (Grad-CAM)
Each prediction includes a activation map overlay that highlights which regions of the casting part influenced the classification decision. This transparency is critical for industrial auditing.

### Containerization
A multi-stage `Dockerfile` is provided to package the application into a lean production-ready image.

## Testing
Comprehensive tests covering the model outputs and API endpoints:
```bash
pytest tests/ -v
```

## License
MIT