import os
import sys
import shutil
from pathlib import Path

# Agregar src a path para importar config
sys.path.append(str(Path(__file__).parent.parent))
from src.config import KAGGLE_DATASET, RAW_DATA_DIR

def generate_synthetic_data(base_path: Path):
    """
    Genera un dataset sintético estructurado exactamente como el original de Kaggle.
    Muy útil para CI/CD tests o si no hay credenciales de Kaggle disponibles.
    """
    print("Generando dataset sintético de prueba...")
    import numpy as np
    from PIL import Image, ImageDraw

    splits = {'train': 100, 'test': 20}
    classes = {'def_front': 'defective', 'ok_front': 'ok'}

    for split, count in splits.items():
        for cls_dir, _ in classes.items():
            dir_path = base_path / split / cls_dir
            dir_path.mkdir(parents=True, exist_ok=True)
            
            for i in range(count):
                # Crear imagen grisácea que resembla metal fundido (casting)
                img = Image.new('RGB', (300, 300), color=(128, 128, 130))
                draw = ImageDraw.Draw(img)
                # Dibujar un circulo (el impulsor de la bomba)
                draw.ellipse([50, 50, 250, 250], fill=(160, 160, 165))
                
                # Si es defectuoso, dibujamos una grieta o mancha oscura
                if cls_dir == 'def_front':
                    # Grieta aleatoria
                    x1, y1 = np.random.randint(100, 150), np.random.randint(100, 150)
                    draw.line([x1, y1, x1+np.random.randint(20, 60), y1+np.random.randint(20, 60)], fill=(50, 50, 50), width=3)
                
                img_name = f"cast_{cls_dir}_{split}_{i}.jpeg"
                img.save(dir_path / img_name)
    print(f"Dataset sintético creado en {base_path}")

def main():
    try:
        import kaggle
        print(f"Descargando {KAGGLE_DATASET} desde Kaggle...")
        kaggle.api.dataset_download_cli(KAGGLE_DATASET, path=str(RAW_DATA_DIR), unzip=True)
        print("Dataset descargado exitosamente.")
        
        # El dataset suele venir en una carpeta, vamos a estructurarlo
        dataset_inner = RAW_DATA_DIR / "casting_data" / "casting_data"
        if dataset_inner.exists():
            print("Moviendo datos a la estructura correcta...")
            for folder in dataset_inner.iterdir():
                if folder.is_dir():
                    shutil.move(str(folder), str(RAW_DATA_DIR / folder.name))
            shutil.rmtree(str(RAW_DATA_DIR / "casting_data"))
            
    except Exception as e:
        print(f"\n[!] Error intentando usar la API de Kaggle:")
        print(f"Razon: {e}")
        print("\nPara descargar el dataset real, necesitas el archivo `kaggle.json` en ~/.kaggle/")
        print("Cayendo en modo fallback: Creación de Dataset Sintético para demostración.\n")
        generate_synthetic_data(RAW_DATA_DIR)

if __name__ == "__main__":
    main()
