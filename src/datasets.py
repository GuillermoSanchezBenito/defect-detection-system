import os
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class CastingDataset(Dataset):
    """
    Dataset loader para el Casting Product Defect Detection.
    Espera una estructura de datos tipo:
    data_dir/
       ├── def_front/  # defectuosas
       └── ok_front/   # buenas (ok)
    """
    def __init__(self, data_dir: str | Path, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        self.image_paths = []
        self.labels = []
        
        # Clase 0: OK, Clase 1: DEFFECTIVE (es mas intuitivo que 1 sea la anomalia)
        # Kaggle nombra las carpetas como def_front y ok_front
        self.class_to_idx = {"ok_front": 0, "def_front": 1}
        
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = self.data_dir / class_name
            if not class_dir.exists():
                print(f"[Aviso] Directorio de clase no encontrado: {class_dir}")
                continue
            
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(class_dir / img_name)
                    self.labels.append(class_idx)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = np.array(image)
        label = self.labels[idx]

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, label

def get_transforms(split: str, image_size=(224, 224)):
    """
    Construye el pipeline de transformaciones usando Albumentations.
    Aplica augmentations controladas y simulando industria real para train.
    """
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    if split == "train":
        return A.Compose([
            A.Resize(image_size[0], image_size[1]),
            # Variaciones luminicas ligeras debido a sombras o intensidad de la lampara LED
            A.RandomBrightnessContrast(p=0.4),
            # Flips porque el impulsor metalico es redondo
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            # Rotacion segura para piezas circulares
            A.Rotate(limit=90, p=0.8),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Resize(image_size[0], image_size[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
