import torch
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.config import RAW_DATA_DIR, MODELS_DIR, BATCH_SIZE, NUM_WORKERS, IMAGE_SIZE, CLASSES
from src.datasets import CastingDataset, get_transforms
from src.models.classifier import get_model

def evaluate():
    test_dir = RAW_DATA_DIR / "test"
    if not test_dir.exists():
        print("Data de prueba no encontrada. Ejecuta scripts/download_data.py primero.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluando en dispositivo: {device}")

    # Dataset y DataLoader
    test_dataset = CastingDataset(data_dir=test_dir, transform=get_transforms("val", IMAGE_SIZE))
    test_loader = DataLoader(
        test_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    # Modelo
    model_path = MODELS_DIR / "best_model.pth"
    model = get_model(pretrained=False)
    
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Mejor modelo cargado.")
    else:
        print(f"[Aviso] No se encontró {model_path}. Evaluando pesos inicializados al azar.")

    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Evaluando"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Calcular Métricas
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')

    print("\n--- Resultados de Evaluación ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("-" * 32)
    
    print("\nDetalle por clase:")
    print(classification_report(all_labels, all_preds, target_names=CLASSES))

if __name__ == "__main__":
    evaluate()
