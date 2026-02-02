import cv2
import torch
import torch.nn as nn
import numpy as np
import pickle
import time
from mediapipe.python.solutions import hands as mp_hands
from mediapipe.python.solutions import drawing_utils as mp_drawing
from google import genai

import os
# 1. ARQUITECTURA DEL MODELO (Igual a la de entrenamiento)
class ESPEModel(nn.Module):
    def __init__(self, input_size, num_classes):
        super(ESPEModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )
    def forward(self, x): return self.network(x)

# 2. CARGA DE RECURSOS
try:
    with open('encoder_espe.pkl', 'rb') as f:
        encoder = pickle.load(f)
    classes = encoder.classes_
    model = ESPEModel(63, len(classes))
    model.load_state_dict(torch.load('modelo_espe.pth'))
    model.eval()
    print(f"✅ Modelo cargado con éxito. Clases: {classes}")
except Exception as e:
    print(f"❌ Error al cargar archivos del modelo: {e}")
    exit()

# 3. CONFIGURACIÓN DE IA (GOOGLE GENAI - VERSIÓN 2026)
# Reemplaza con tu API Key real
client = genai.Client(api_key="AIzaSyAIj1lPQFacCLKH_Lrp83q0jj9UrGWxwVE", http_options={'api_version': 'v1'})
def consultar_llm_espe(texto_sucio):
    # Respuestas locales si falla la nube (Plan B)
    respuestas_locales = {
        "A": "Bloque A: Edificio administrativo y Rectorado.",
        "B": "Bloque B: Aulas de pregrado y laboratorios de computación.",
        "E": "ESPE: Universidad de las Fuerzas Armadas, campus Sangolquí.",
        "L": "Biblioteca: Horario de atención de 07:30 a 19:00."
    }
    
    if not texto_sucio.strip():
        return "⚠️ Sin seña detectada."

    try:
        # Intento con Gemini 1.5 Flash
        response = client.models.generate_content(
            model="gemini-1.5-flash", 
            contents=f"Resumen corto sobre {texto_sucio} en la Universidad ESPE."
        )
        return response.text
    except:
        # Si falla la red, busca en el diccionario local
        letra_principal = texto_sucio[0].upper()
        return respuestas_locales.get(letra_principal, f"Detectado: {texto_sucio}. (Modo local activo)")
# 4. VARIABLES DE ESTADO Y PIPELINE
palabra_actual = ""
letra_detectada = ""
contador_estabilidad = 0
ultima_letra = ""
prediccion_confianza = 0.0

# Inicializar MediaPipe
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

print("🚀 Sistema iniciado. Presiona ESPACIO para preguntar al LLM, 'ESC' para salir.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)

    letra_detectada = "..." # Reset visual por frame

    if res.multi_hand_landmarks:
        for hand_lms in res.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_lms, mp_hands.HAND_CONNECTIONS)
            
            # Procesar coordenadas
            coords = []
            for lm in hand_lms.landmark:
                coords.extend([lm.x, lm.y, lm.z])
            
            # Predicción con Red Neuronal
            input_tensor = torch.FloatTensor(coords).unsqueeze(0)
            with torch.no_grad():
                output = model(input_tensor)
                probArr = torch.softmax(output, dim=1)
                confianza, pred = torch.max(probArr, 1)
                prediccion_confianza = confianza.item()
                
            if prediccion_confianza > 0.85: # Umbral de seguridad
                letra_detectada = classes[pred.item()]
                
                # Lógica de acumulación por estabilidad
                if letra_detectada == ultima_letra:
                    contador_estabilidad += 1
                else:
                    contador_estabilidad = 0
                    ultima_letra = letra_detectada
                
                # Si la mano se mantiene quieta por 15 frames, agregamos la letra
                if contador_estabilidad == 15:
                    # Evitamos repetir la misma letra consecutiva en la palabra
                    if not palabra_actual or letra_detectada != palabra_actual[-1]:
                        palabra_actual += letra_detectada
                    contador_estabilidad = 0

    # 5. INTERFAZ GRÁFICA (UI)
    # Fondo para el texto
    cv2.rectangle(frame, (0, h-90), (w, h), (40, 40, 40), -1)
    
    # Mostrar Letra y Confianza
    color_conf = (0, 255, 0) if prediccion_confianza > 0.9 else (0, 255, 255)
    cv2.putText(frame, f"LETRA: {letra_detectada} ({prediccion_confianza:.2f})", 
                (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1, color_conf, 2)
    
    # Mostrar Palabra Acumulada
    cv2.putText(frame, f"PALABRA: {palabra_actual}", 
                (20, h-40), cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
    
    # Instrucciones
    cv2.putText(frame, "[ESPACIO] Enviar a IA  [ESC] Salir", 
                (w-350, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow('ESPE - Traductor Multimodal de Senas', frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '): # ESPACIO: Consultar LLM
        print(f"📡 Enviando secuencia '{palabra_actual}' al cerebro de Google...")
        respuesta = consultar_llm_espe(palabra_actual)
        print(f"\n🤖 ESPE AI RESPONDE:\n{respuesta}\n")
        palabra_actual = "" # Limpiar tras consulta
        
    elif key == ord('c'): # Tecla C para limpiar palabra manualmente
        palabra_actual = ""
        
    elif key == 27: # ESC
        break

cap.release()
cv2.destroyAllWindows()