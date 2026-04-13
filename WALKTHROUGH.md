# 🗺️ Walkthrough: Sistema de Detección de Defectos

Una guía práctica paso-a-paso para entender, entrenar y desplegar el sistema.

---

## 📍 Índice de Navegación

1. [Estructura del Proyecto](#estructura-del-proyecto)
2. [Entender la Configuración](#entender-la-configuración)
3. [Preparar los Datos](#preparar-los-datos)
4. [Entrenar el Modelo](#entrenar-el-modelo)
5. [Evaluar el Rendimiento](#evaluar-el-rendimiento)
6. [Servir la API](#servir-la-api)
7. [Ejecutar Tests](#ejecutar-tests)
8. [Containerizar y Desplegar](#containerizar-y-desplegar)
9. [Troubleshooting](#troubleshooting)

---

## Estructura del Proyecto

```
defect-detection-system/
│
├── 📂 data/                          # Datos (git-ignored)
│   └── raw/
│       ├── train/
│       │   ├── ok_front/          # Buenas piezas
│       │   └── def_front/         # Piezas defectuosas
│       └── test/
│
├── 📂 models/                        # Checkpoints entrenados (git-ignored)
│   └── best_model.pth              # Mejor modelo guardado
│
├── 📂 scripts/                       # Utilidades ejecutables
│   ├── download_data.py            # Descarga dataset de Kaggle
│   ├── train.py                    # Entrena el modelo
│   └── evaluate.py                 # Evalúa métricas
│
├── 📂 src/                           # Código fuente
│   ├── config.py                   # ⚙️ PUNTO DE CONFIGURACIÓN PRINCIPAL
│   ├── datasets.py                 # PyTorch Dataset + Augmentations
│   ├── inference.py                # Clase DefectDetector
│   ├── models/
│   │   ├── classifier.py           # ResNet-34 / EfficientNet-B0
│   │   └── explain.py              # Grad-CAM explainability
│   └── api/
│       ├── main.py                 # FastAPI application
│       └── schemas.py              # Pydantic models
│
├── 📂 tests/                         # Tests unitarios
│   ├── test_model.py               # Tests del modelo
│   └── test_api.py                 # Tests de la API
│
├── requirements.txt                 # 📦 Dependencias Python
├── Dockerfile                       # 🐳 Build de imagen Docker
├── .gitignore                       # Git exclusions
├── README.md                        # Documentación principal
└── COMPLETION_REPORT.md            # Estado de finalización
```

---

## Entender la Configuración

### Archivo: `src/config.py`

Este archivo centraliza TODA la configuración del proyecto. Antes de entrenar, revisa:

```python
# ============ MODELOS ============
MODEL_NAME = "resnet34"        # Cambiar por "efficientnet_b0" si quieres
NUM_CLASSES = 2                # OK vs DEFECTIVE

# ============ ENTRENAMIENTO ============
EPOCHS = 10                    # Aumentar para mejorar
BATCH_SIZE = 32                # Reducir si hay OOM en GPU
LEARNING_RATE = 1e-4          # Learning rate del optimizador
NUM_WORKERS = 0                # CPUs para data loading (0 en Windows)

# ============ DATOS ============
IMAGE_SIZE = (224, 224)        # Tamaño de entrada
KAGGLE_DATASET = "ravirajsinh45/real-life-industrial-dataset-of-casting-product"

# ============ PATHS ============
# ROOT_DIR, DATA_DIR, MODELS_DIR se calculan automáticamente
```

**💡 Cómo customizar:**

```python
# Opción 1: Cambiar modelo
MODEL_NAME = "efficientnet_b0"    # Más rápido para inference
EPOCHS = 20                       # Más entrenamiento

# Opción 2: Ajustar para GPU
BATCH_SIZE = 64                   # GPU puede procesar más
NUM_WORKERS = 4                   # Parallelizar data loading
```

---

## Preparar los Datos

### Paso 1: Generar o Descargar Dataset

**Opción A: Dataset Sintético (FÁCIL - sin Kaggle API)**

```bash
python scripts/download_data.py
```

Genera:
- Train: 100 ok + 100 defective = 200 imágenes
- Test: 20 ok + 20 defective = 40 imágenes

**Opción B: Dataset Real (Requiere credenciales Kaggle)**

1. Registrarse en https://www.kaggle.com
2. Ir a Settings → API → Download `kaggle.json`
3. Guardar en `~/.kaggle/kaggle.json` (Linux/Mac) o `C:\Users\<user>\.kaggle\` (Windows)
4. Ejecutar:

```bash
python scripts/download_data.py
```

Descargará automáticamente el dataset real (~7000 imágenes).

### Paso 2: Verificar estructura

```bash
# Windows
dir data\raw\train\ok_front
dir data\raw\train\def_front
dir data\raw\test\ok_front
dir data\raw\test\def_front

# Linux/Mac
ls data/raw/train/ok_front/
ls data/raw/train/def_front/
ls data/raw/test/ok_front/
ls data/raw/test/def_front/
```

Deberías ver archivos `.jpg` o `.jpeg` en cada carpeta.

---

## Entrenar el Modelo

### Entrenamiento Básico

```bash
python scripts/train.py
```

**Salida esperada:**

```
Usando dispositivo: cpu
Cargando datos...

Época 1/10
--------------------
Training: 100%|████████| 7/7 [00:15<00:00]
Train Loss: 0.6532 | Train Acc: 65.50%
Validation: 100%|████████| 2/2 [00:02<00:00]
Val Loss: 0.5234 | Val Acc: 72.50%
=> Validacion mejoró. Guardando mejor modelo...

...

Entrenamiento finalizado.
Mejor modelo guardado en: models/best_model.pth
```

### Cambiar Configuración de Entrenamiento

**Entrenar con EfficientNet-B0 (mejor accuracy):**

```python
# En src/config.py
MODEL_NAME = "efficientnet_b0"
EPOCHS = 15
BATCH_SIZE = 16
```

```bash
python scripts/train.py
```

**Entrenar más tiempo (convergencia mejor):**

```python
# En src/config.py
EPOCHS = 50
```

### Monitorear Entrenamiento

El script imprime automáticamente:
- Loss y Accuracy en cada época
- Mejor modelo se guarda en `models/best_model.pth`
- Learning rate se ajusta automáticamente (ReduceLROnPlateau)

---

## Evaluar el Rendimiento

### Ejecutar Evaluación

```bash
python scripts/evaluate.py
```

**Salida esperada:**

```
Usando dispositivo: cpu
Evaluando en dispositivo: cpu
Evaluando: 100%|████████| 2/2 [00:01<00:00]

--- Resultados de Evaluación ---
Accuracy:  0.8750
Precision: 0.8947
Recall:    0.8750
F1 Score:  0.8833
--------------------------------

Detalle por clase:
              precision    recall  f1-score   support
           defective       0.89      0.90      0.89        20
                  ok       0.89      0.87      0.88        20

        macro avg       0.89      0.89      0.89        40
     weighted avg       0.89      0.88      0.89        40
```

### Interpretación de Métricas

| Métrica | Interpretación |
|---------|----------------|
| **Accuracy** | % total de predicciones correctas (0-1) |
| **Precision** | De los predichos como defective, ¿cuántos lo eran realmente? |
| **Recall** | De todos los defective reales, ¿cuántos encontramos? |
| **F1-Score** | Balance entre precision y recall (mejor para datos desbalanceados) |

**🎯 Objetivos razonables:**
- Dataset sintético: 75-85% F1
- Dataset real de Kaggle: 95%+ F1 (con buen entrenamiento)

---

## Servir la API

### Iniciar el Servidor

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

**Salida:**

```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
INFO:     Press CTRL+C to quit
```

### Acceder a la API

**1. Interfaz Swagger Interactive:**
```
http://localhost:8000/docs
```

Aquí puedes:
- Ver todos los endpoints
- Probar endpoints interactivamente
- Ver el esquema de requests/responses

**2. Health Check:**

```bash
curl http://localhost:8000/
# Respuesta:
# {"message":"API de Detección de Defectos en Piezas Funcional"}
```

**3. Hacer Predicción desde cURL:**

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@path/to/image.jpg" \
  -F "return_heatmap=false"

# Respuesta:
# {
#   "prediction": "ok",
#   "confidence": 0.9234
# }
```

**4. Predicción con Explicabilidad (Grad-CAM):**

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@path/to/image.jpg" \
  -F "return_heatmap=true" \
  > response.json

# response.json contiene:
# {
#   "prediction": "defective",
#   "confidence": 0.8756,
#   "heatmap_base64": "<base64 encoded image>"
# }
```

### Usar en Python

```python
from src.inference import DefectDetector
from PIL import Image

# Cargar detector
detector = DefectDetector()

# Predicción simple
img = Image.open("casting_piece.jpg")
result = detector.predict(img, return_cam=False)
print(f"Predicción: {result['prediction']}")
print(f"Confianza: {result['confidence']:.2%}")

# Con explicabilidad
result_cam = detector.predict(img, return_cam=True)
# result_cam['heatmap'] es un numpy array que puedes visualizar
```

---

## Ejecutar Tests

### Tests Disponibles

```bash
# Todos los tests
pytest tests/ -v

# Solo tests de modelo
pytest tests/test_model.py -v

# Solo tests de API
pytest tests/test_api.py -v

# Con coverage
pytest tests/ --cov=src --cov-report=html
```

### Entender Los Tests

**test_model.py:**
- ✅ Verifica que ResNet-34/EfficientNet-B0 tengan output correcto
- ✅ Valida forma de tensor (batch_size, num_classes)

**test_api.py:**
- ✅ Health check del endpoint raíz
- ✅ Rechazo de archivos inválidos
- ✅ Predicción con imagen válida

### Si un test falla

```
❌ test_predict_valid_dummy_image FAILED
AssertionError: 503 != 200

Posibles causas:
1. Modelo no está en models/best_model.pth
   → Solución: Ejecutar python scripts/train.py

2. Error en importación
   → Solución: Verificar PYTHONPATH, reinstalar dependencias

3. Error en Grad-CAM (versión incompatible)
   → Solución: pip install --upgrade pytorch-grad-cam
```

---

## Containerizar y Desplegar

### Construir Imagen Docker

```bash
docker build -t defect-detector:latest .
```

**Qué sucede:**
1. Builder stage instala dependencias pesadas (PyTorch, etc)
2. Runtime stage copia solo lo necesario (~900 MB)
3. Expone puerto 8000

### Ejecutar Contenedor

```bash
# Con modelo local
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  defect-detector:latest

# Windows (usar %cd% en lugar de $(pwd))
docker run -p 8000:8000 \
  -v %cd%\models:/app/models \
  defect-detector:latest
```

**Más opciones:**

```bash
# Con límite de memoria
docker run -p 8000:8000 \
  -m 2g \
  -v $(pwd)/models:/app/models \
  defect-detector:latest

# Ejecutar en background
docker run -d \
  --name defect-api \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  defect-detector:latest
```

### Verificar Contenedor

```bash
# Ver logs
docker logs defect-api

# Probar endpoint
curl http://localhost:8000/

# Detener
docker stop defect-api
```

---

## Troubleshooting

### "ModuleNotFoundError" al importar paquetes

**Problema:** `ModuleNotFoundError: No module named 'torch'`

```bash
# Solución
pip install -r requirements.txt
```

### "No se encuentra dataset"

**Problema:** `FileNotFoundError: No se encontraron los datos en C:\...\data\raw`

```bash
# Solución
python scripts/download_data.py
```

### Errores de memoria (OOM)

**Problema:** `RuntimeError: CUDA out of memory`

En `src/config.py`:
```python
BATCH_SIZE = 16           # Reducir (era 32)
NUM_WORKERS = 0           # Reducir (era 4)
```

Luego:
```bash
python scripts/train.py
```

### API no responde en localhost:8000

**Problema:** `ConnectionError: Cannot connect to http://localhost:8000`

```bash
# 1. Verificar que uvicorn está ejecutándose
# 2. Verificar puerto no está ocupado
netstat -an | grep 8000    # Linux/Mac
netstat -ano | findstr 8000 # Windows

# 3. Intentar puerto diferente
uvicorn src.api.main:app --port 8001
```

### Docker "permission denied"

**Problema:** `permission denied while trying to connect to Docker daemon`

```bash
# Linux - agregar usuario a grupo docker
sudo usermod -aG docker $USER
# Luego logout y login

# Windows - asegurar Docker Desktop está ejecutándose
```

### Tests fallando aleatoriamente

**Posible causa:** Datos no resueltos correctamente

```bash
# Solución: Limpiar caché y regenerar datos
rm -rf data/raw
python scripts/download_data.py

# Luego tests
pytest tests/ -v
```

---

## 📚 Archivos Importantes a Recordar

| Archivo | Propósito | Editar si... |
|---------|-----------|-------------|
| `src/config.py` | Configuración central | Quieres cambiar modelo, epochs, batch_size |
| `src/datasets.py` | Dataset + Augmentations | Necesitas más augmentations |
| `src/models/classifier.py` | Arquitecturas modelo | Quieres agregar nuevos modelos |
| `scripts/train.py` | Loop de entrenamiento | Quieres cambiar optimizer, loss, scheduler |
| `scripts/evaluate.py` | Evaluación | Quieres métricas diferentes |
| `src/api/main.py` | Servidor FastAPI | Quieres nuevos endpoints |
| `Dockerfile` | Containerización | Necesitas librerías adicionales en contenedor |
| `requirements.txt` | Dependencias | Actualizas librerías |

---

## ✅ Checklist de Próximos Pasos

**Para comenzar:**
- [ ] Clonar repositorio
- [ ] Crear venv: `python -m venv venv`
- [ ] Activar: `source venv/bin/activate` (o `.venv\Scripts\activate` en Windows)
- [ ] Instalar: `pip install -r requirements.txt`

**Para entrenar:**
- [ ] Descargar datos: `python scripts/download_data.py`
- [ ] Ejecutar pruebas: `pytest tests/ -v`
- [ ] Entrenar: `python scripts/train.py`
- [ ] Evaluar: `python scripts/evaluate.py`

**Para servir:**
- [ ] Iniciar API: `uvicorn src.api.main:app --reload`
- [ ] Visitar: `http://localhost:8000/docs`
- [ ] Probar predicción

**Para deploying:**
- [ ] Construir Docker: `docker build -t defect-detector:latest .`
- [ ] Correr: `docker run -p 8000:8000 -v $(pwd)/models:/app/models defect-detector:latest`

---

## 🎯 Casos de Uso Común

### Caso 1: "Quiero entrenar rápido"
```python
# src/config.py
MODEL_NAME = "resnet34"      # Más rápido que EfficientNet
EPOCHS = 5                   # Poco entrenamiento
BATCH_SIZE = 64              # GPU friendy
```

### Caso 2: "Quiero máxima precisión"
```python
# src/config.py
MODEL_NAME = "efficientnet_b0"   # Mejor accuracy/efficiency
EPOCHS = 50                      # Mucho entrenamiento
BATCH_SIZE = 32
LEARNING_RATE = 1e-5             # Más conservador
```

### Caso 3: "Quiero explicabilidad en cada predicción"
```python
# Al usar API
curl -X POST "http://localhost:8000/predict" \
  -F "file=@image.jpg" \
  -F "return_heatmap=true"    # 👈 Esto habilita Grad-CAM
```

### Caso 4: "Quiero deployar a producción"
```bash
# 1. Entrenar con dataset real
python scripts/download_data.py  # Dataset real de Kaggle
python scripts/train.py

# 2. Construir Docker
docker build -t my-company/defect-detector:v1.0 .

# 3. Subir a registry
docker push my-company/defect-detector:v1.0

# 4. Deploying a Kubernetes, etc
kubectl apply -f deployment.yaml  # Requiere crear este archivo
```

---

## 🤝 Soporte

Si encuentras problemas:

1. Revisar [Troubleshooting](#troubleshooting)
2. Revisar logs de la aplicación
3. Ejecutar tests: `pytest tests/ -v`
4. Verificar configuración en `src/config.py`

---

**¡Ahora estás listo para usar el Sistema de Detección de Defectos!** 🚀

