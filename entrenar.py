import os

# Soluciona conflicto con múltiples librerías OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO
import torch

def main():
    # Verificar disponibilidad de GPU
    if torch.cuda.is_available():
        device = "cuda"
        print("✅ GPU detectada")
    else:
        device = "cpu"
        print("⚠️ No se detectó GPU, se usará CPU")

    # Ruta al archivo YAML del dataset
    data_yaml = "dataset final/data_final.yaml"  # Ajusta si es necesario

    # Ruta al modelo preentrenado
    model_path = "model/yolov8l.pt"

    # Cargar el modelo
    model = YOLO(model_path)

    # Entrenar el modelo
    model.train(
        data=data_yaml,
        epochs=100,
        imgsz=640,
        batch=16,
        device=device,
        name="yolo8l_custom"
    )

# 🔒 Protección requerida para multiprocessing en Windows
if __name__ == '__main__':
    main()