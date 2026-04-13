import os
from pathlib import Path

# Paths
ROOT_DIR = Path(__file__).parent.parent.resolve()
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT_DIR / "models"

# Dataset (Casting Product)
# Kaggle identifier for the dataset
KAGGLE_DATASET = "ravirajsinh45/real-life-industrial-dataset-of-casting-product"
IMAGE_SIZE = (224, 224) 

# Training Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
EPOCHS = 10
NUM_WORKERS = os.cpu_count() if os.name != 'nt' else 0 # safe default for Windows

# Model Settings
MODEL_NAME = "resnet34" # Options: "resnet34", "efficientnet_b0"
NUM_CLASSES = 2 
CLASSES = ["defective", "ok"]

# API
API_HOST = "0.0.0.0"
API_PORT = 8000
