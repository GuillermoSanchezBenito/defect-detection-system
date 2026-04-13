from pydantic import BaseModel, Field
from typing import Optional

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="La clase predicha (ok o defective)")
    confidence: float = Field(..., description="Confianza de la predicción (0.0 a 1.0)")
    heatmap_base64: Optional[str] = Field(None, description="Heatmap Grad-CAM en formato base64 si se solicitó")

class RootResponse(BaseModel):
    message: str = Field(..., description="Mensaje de estado de la API")
