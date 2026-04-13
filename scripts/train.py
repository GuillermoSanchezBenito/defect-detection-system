import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path

from src.config import (
    RAW_DATA_DIR, 
    MODELS_DIR, 
    BATCH_SIZE, 
    LEARNING_RATE, 
    EPOCHS, 
    NUM_WORKERS,
    IMAGE_SIZE
)
from src.datasets import CastingDataset, get_transforms
from src.models.classifier import get_model

def get_dataloaders():
    """Inicializa Datasets y DataLoaders"""
    train_dir = RAW_DATA_DIR / "train"
    test_dir = RAW_DATA_DIR / "test"
    
    # Asegúrate de haber bajado la data
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(f"No se encontraron los datos en {RAW_DATA_DIR}. Ejecuta el script de download primero.")

    train_dataset = CastingDataset(data_dir=train_dir, transform=get_transforms("train", IMAGE_SIZE))
    val_dataset = CastingDataset(data_dir=test_dir, transform=get_transforms("val", IMAGE_SIZE))
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for inputs, labels in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{100*correct/total:.2f}%"})
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Validation"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")
    
    train_loader, val_loader = get_dataloaders()
    model = get_model(pretrained=True).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Scheduler para decaer learning rate
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, verbose=True)
    
    best_loss = float('inf')
    best_model_path = MODELS_DIR / "best_model.pth"
    
    for epoch in range(EPOCHS):
        print(f"\nÉpoca {epoch+1}/{EPOCHS}")
        print("-" * 20)
        
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
        
        scheduler.step(val_loss)
        
        if val_loss < best_loss:
            best_loss = val_loss
            print("=> Validacion mejoró. Guardando mejor modelo...")
            torch.save(model.state_dict(), best_model_path)
            
    print("\nEntrenamiento finalizado.")

if __name__ == "__main__":
    main()
