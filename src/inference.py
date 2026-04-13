import torch
import numpy as np
from PIL import Image
import cv2
from pathlib import Path

from src.models.classifier import get_model
from src.models.explain import GradCAMExplainer
from src.datasets import get_transforms
from src.config import MODELS_DIR, IMAGE_SIZE, CLASSES

class DefectDetector:
    def __init__(self, model_path: Path | str = None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = get_model(pretrained=False) # Architecture only
        
        if model_path is None:
            model_path = MODELS_DIR / "best_model.pth"
            
        if Path(model_path).exists():
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
        else:
            print(f"[Warning] No se encontró el modelo en {model_path}. Usando pesos no entrenados.")
            
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = get_transforms("val", IMAGE_SIZE)
        
        self.explainer = GradCAMExplainer(self.model)

    def predict(self, image: Image.Image | np.ndarray, return_cam=False):
        """
        Inferencia sobre una sola imagen.
        Devuelve: dict con predicción, confianza y heatmap (opcional).
        """
        # Preparar imagen
        if isinstance(image, Image.Image):
            image = image.convert("RGB")
            img_np = np.array(image)
        else:
            img_np = image
            
        # Aplicamos transformacion para inferencia (redimensionado y normalizado)
        # La forma esperada por albumentations es un dict {"image": img}
        transformed = self.transform(image=img_np)
        input_tensor = transformed["image"].unsqueeze(0).to(self.device)
        
        # Inferencia
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            confidence, preds = torch.max(probs, 1)
            
        class_idx = preds.item()
        class_name = CLASSES[class_idx]
        conf_score = confidence.item()
        
        result = {
            "prediction": class_name,
            "confidence": conf_score,
            "class_idx": class_idx
        }
        
        # Generar Explicabilidad (Grad-CAM)
        if return_cam:
            heatmap = self.explainer.generate_heatmap(input_tensor, img_np, IMAGE_SIZE)
            if heatmap is not None:
                result["heatmap"] = heatmap

        return result
