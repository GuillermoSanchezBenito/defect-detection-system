import pytest
from fastapi.testclient import TestClient
import io
from PIL import Image
import sys
from pathlib import Path

# Agregar root a PYTHONPATH
sys.path.append(str(Path(__file__).parent.parent))

# Import api module
from src.api.main import app, load_model

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_model():
    """Initializes model for test client"""
    load_model()
    yield

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()

def test_predict_invalid_file():
    # Enviar un archivo de texto en lugar de imagen
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"dummy content", "text/plain")}
    )
    assert response.status_code == 400

def test_predict_valid_dummy_image():
    # Crear pseudo-imagen en memoria
    img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()

    response = client.post(
        "/predict",
        files={"file": ("dummy.jpg", img_byte_arr, "image/jpeg")},
        data={"return_heatmap": "False"}
    )
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "confidence" in data
    assert data["confidence"] >= 0.0 and data["confidence"] <= 1.0
