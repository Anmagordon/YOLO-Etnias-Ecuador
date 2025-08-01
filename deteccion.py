import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # ← Solución temporal para conflicto de libiomp5md.dll

import cv2
from ultralytics import YOLO

def main():
    # Ruta al modelo entrenado
    model_path = 'runs/detect/yolo8s_custom10/weights/best.pt'
    model = YOLO(model_path)

    # Iniciar cámara
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] No se pudo acceder a la cámara.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] No se pudo leer el frame.")
            break

        # Inferencia
        results = model(frame, device='cuda' if model.device.type == 'cuda' else 'cpu')
        annotated_frame = results[0].plot()

        # Mostrar
        cv2.imshow("YOLO - Webcam", annotated_frame)

        if cv2.waitKey(1) == 27:  # ESC para salir
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()