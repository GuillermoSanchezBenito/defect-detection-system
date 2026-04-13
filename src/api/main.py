import io
import base64
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np

# Añadir el path al PYTHONPATH dinamicamente o asumir ejecucion desde root
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.inference import DefectDetector

app = FastAPI(
    title="Casting Defect Detection API",
    description="API para clasificar piezas metalicas de motores (ok/defective) con Grad-CAM",
    version="1.0.0"
)

# Inicializar modelo globalmente en el arranque
# (en la vida real se haria con un evento de lifespan de FastAPI)
detector = None

@app.on_event("startup")
def load_model():
    global detector
    print("Cargando modelo en memoria...")
    try:
        detector = DefectDetector()
        print("Modelo cargado exitosamente.")
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")

@app.get("/")
def read_root():
    return {"message": "API de Detección de Defectos en Piezas Funcional"}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...), return_heatmap: bool = Form(False)):
    """
    Endpoint de prediccion. Recibe una imagen y opcionalmente retorna el heatmap de explicabilidad codificado en base64.
    """
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        return JSONResponse(status_code=400, content={"message": "El archivo debe ser una imagen (jpeg, png)."})
    
    try:
        # Leer la imagen
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        # Inferencia
        global detector
        if detector is None:
            return JSONResponse(status_code=503, content={"message": "El modelo no se cargó correctamente."})
            
        result = detector.predict(image, return_cam=return_heatmap)
        
        response = {
            "prediction": result["prediction"],
            "confidence": result["confidence"],
        }
        
        # Codificar Heatmap en caso de solicitarlo
        if return_heatmap and "heatmap" in result:
            from PIL import Image as PILImage
            cam_img = PILImage.fromarray(result["heatmap"].astype("uint8"))
            buffered = io.BytesIO()
            cam_img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
            response["heatmap_base64"] = img_str
            
        return response

    except Exception as e:
        return JSONResponse(status_code=500, content={"message": f"Error interno en inferencia: {str(e)}"})
