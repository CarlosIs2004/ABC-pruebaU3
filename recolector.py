import cv2
import csv
import time
import mediapipe as mp

# IMPORTACIÓN DIRECTA PARA EVITAR ATTRIBUTE ERROR
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_drawing

# 1. Configuración del modelo
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.7, 
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
archivo_data = 'datos_espe.csv'

print("--- RECOLECTOR ESPE ---")
print("Instrucciones: Haz la seña y MANTÉN PRESIONADA la letra en tu teclado.")
print("Presiona 'ESC' para cerrar el programa.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)

    if res.multi_hand_landmarks:
        for hand_lms in res.multi_hand_landmarks:
            # Dibujamos usando mp_drawing (el nuevo nombre)
            mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # Lógica de grabación
            key = cv2.waitKey(1) & 0xFF
            
            # Si se presiona una letra (A-Z)
            if 97 <= key <= 122:  # letras minúsculas
                letra = chr(key).upper()
                data = []
                for lm in hand_lms.landmark:
                    # Guardamos X, Y, Z de cada uno de los 21 puntos
                    data.extend([lm.x, lm.y, lm.z])
                
                data.append(letra) # Etiqueta final
                
                with open(archivo_data, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(data)
                
                # Feedback visual en pantalla
                cv2.putText(frame, f"GRABANDO: {letra}", (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            elif key == 27: # Tecla ESC para salir
                cap.release()
                cv2.destroyAllWindows()
                exit()

    cv2.imshow('Recoleccion de Datos - Proyecto ESPE', frame)
    
    # Necesario para que la ventana de OpenCV responda
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()