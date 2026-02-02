# 🤟 ESPE - Traductor Multimodal de Señas

Sistema completo de reconocimiento de lenguaje de señas basado en aprendizaje automático e inteligencia artificial. Utiliza **MediaPipe** para capturar landmarks de manos, un modelo de red neuronal en **PyTorch** para clasificar gestos, e integración con **Google Gemini** para proporcionar contexto de la Universidad ESPE.

---

## 📋 Descripción del Proyecto

El proyecto consta de tres módulos principales:

1. **Recolector de Datos** (`recolector.py`): Captura posiciones de manos en tiempo real y almacena las coordenadas en un archivo CSV
2. **Entrenador del Modelo** (`entrenador.py`): Entrena una red neuronal multicapa (MLP) con los datos recopilados
3. **Traductor en Tiempo Real** (`traductor_espe_llm.py`): Detecta gestos en vivo y consulta información de la ESPE mediante IA

---

## 🛠️ Requisitos Previos

- **Sistema Operativo**: Linux, macOS o Windows
- **Python**: 3.8 o superior
- **Cámara web**: Necesaria para capturar video
- **Conexión a Internet**: Para la API de Google Gemini (en `traductor_espe_llm.py`)

---

## 📦 Instalación Completa

### Paso 1: Instalar Python

**En Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install python3 python3-pip python3-venv
python3 --version  # Verificar instalación
```

**En macOS:**
```bash
# Con Homebrew
brew install python3
python3 --version
```

**En Windows:**
- Descargar desde: https://www.python.org/downloads/
- Marcar la opción "Add Python to PATH" durante la instalación
- Abrir CMD o PowerShell y verificar:
```bash
python --version
```

### Paso 2: Crear Entorno Virtual (Recomendado)

```bash
# Linux/macOS
python3 -m venv env
source env/bin/activate

# Windows (CMD)
python -m venv env
env\Scripts\activate.bat

# Windows (PowerShell)
python -m venv env
env\Scripts\Activate.ps1
```

### Paso 3: Instalar Dependencias

Con el entorno virtual activado, ejecuta:

```bash
pip install --upgrade pip
pip install opencv-python mediapipe torch pandas scikit-learn google-genai
```

O directamente:
```bash
pip install -r requirements.txt
```

**Detalle de dependencias:**
- `opencv-python`: Captura y procesamiento de video
- `mediapipe`: Detección de landmarks de manos
- `torch`: Framework de aprendizaje automático
- `pandas`: Manipulación de datos
- `scikit-learn`: Herramientas de machine learning
- `google-genai`: API de Google Gemini para IA

---

## 🚀 Uso del Sistema

### Flujo Recomendado

#### 1️⃣ Recolectar Datos de Entrenamiento

```bash
python3 recolector.py
```

**Instrucciones:**
- Se abrirá una ventana con la captura de tu cámara
- Forma una seña con la mano (ej: letra "A")
- **Mantén presionada la tecla** correspondiente en el teclado (a-z)
- La seña será guardada en `datos_espe.csv`
- Repite para todas las letras (A-Z)
- Presiona **ESC** para cerrar

**Datos capturados:**
- 21 puntos de landmarks (x, y, z) por mano = 63 coordenadas
- Cada fila: 63 coordenadas + 1 etiqueta (letra)

#### 2️⃣ Entrenar el Modelo

Una vez recopilados suficientes datos (50-100 muestras por letra recomendado):

```bash
python3 entrenador.py
```

**Proceso:**
- Carga datos desde `datos_espe.csv`
- Divide en 80% entrenamiento, 20% validación
- Entrena una red neuronal por 100 épocas
- Guarda el modelo en `modelo_espe.pth`
- Guarda el encoder de etiquetas en `encoder_espe.pkl`

**Salida esperada:**
```
Entrenando con 26 clases: ['A' 'B' 'C' ... 'Z']
Época [10/100], Perdida: 2.1543
Época [20/100], Perdida: 1.8234
...
¡Modelo guardado como 'modelo_espe.pth'!
```

#### 3️⃣ Ejecutar el Traductor en Tiempo Real

```bash
python3 traductor_espe_llm.py
```

**Controles:**
- **Mostrar seña**: Forma el gesto frente a la cámara
- **ESPACIO**: Envía la palabra deletreada al LLM de Google
- **C**: Limpia la palabra actual
- **ESC**: Sale del programa

**Características:**
- ✅ Reconoce gestos en tiempo real
- ✅ Muestra confianza de predicción (umbral: 85%)
- ✅ Acumula letras con estabilidad (15 frames)
- ✅ Integración con Google Gemini para respuestas contextuales
- ✅ Fallback local si falla la conexión

---

## 📁 Estructura de Archivos

```
ABC PROYECTO/
├── README.md                  # Este archivo
├── recolector.py             # Módulo de recopilación de datos
├── entrenador.py             # Módulo de entrenamiento
├── traductor_espe_llm.py     # Módulo de predicción en tiempo real
├── datos_espe.csv            # Dataset de coordinadas de manos (generado)
├── modelo_espe.pth           # Modelo entrenado PyTorch (generado)
├── encoder_espe.pkl          # Codificador de etiquetas (generado)
└── hand_landmarker.task      # Recurso de MediaPipe
```

---

## 🧠 Arquitectura del Modelo

```
Entrada (63 coordenadas)
        ↓
    Linear(63 → 128)
        ↓
    ReLU
        ↓
    Dropout(0.2)
        ↓
    Linear(128 → 64)
        ↓
    ReLU
        ↓
    Linear(64 → num_clases)
        ↓
    Salida (probabilidades por letra)
```

- **Input**: 21 landmarks × 3 dimensiones (x, y, z) = 63 features
- **Hidden layers**: 128 y 64 neuronas
- **Output**: Número de clases (letras A-Z)
- **Optimizador**: Adam con learning rate 0.001
- **Función de pérdida**: CrossEntropyLoss

---

## 🔧 Configuración de la API Google Gemini

El script `traductor_espe_llm.py` requiere una clave de API de Google Gemini:

1. Ir a: https://aistudio.google.com/apikey
2. Crear una nueva clave de API
3. Copiar la clave
4. En `traductor_espe_llm.py`, reemplazar:
```python
client = genai.Client(api_key="TU_API_KEY_AQUI")
```

> ⚠️ **Seguridad**: Nunca compartas tu API key. Considera usar variables de entorno:

```bash
export GEMINI_API_KEY="tu_clave_aqui"
```

Y en el código:
```python
import os
api_key = os.getenv("GEMINI_API_KEY")
```

---

## 📊 Validación y Debugging

### Verificar Instalación de Dependencias
```bash
python3 -c "import cv2, mediapipe, torch, pandas, sklearn; print('✅ Todas las dependencias instaladas')"
```

### Probar Cámara
```bash
python3 -c "import cv2; cap = cv2.VideoCapture(0); print('✅ Cámara disponible' if cap.isOpened() else '❌ Cámara no disponible')"
```

### Verificar Modelo Entrenado
```bash
python3 -c "import torch, pickle; model = torch.load('modelo_espe.pth'); encoder = pickle.load(open('encoder_espe.pkl', 'rb')); print(f'✅ Modelo cargado. Clases: {encoder.classes_}')"
```

---

## 🐛 Solución de Problemas

| Problema | Solución |
|----------|----------|
| `ModuleNotFoundError: No module named 'mediapipe'` | Ejecutar: `pip install mediapipe` |
| `AttributeError: module 'mediapipe' has no attribute 'solutions'` | Actualizar: `pip install --upgrade mediapipe` |
| Cámara no funciona | Verificar permisos: `sudo chmod 666 /dev/video0` (Linux) |
| Error de API Google Gemini | Verificar clave y conexión a Internet |
| CSV vacío | Asegurarse de mantener presionada la tecla al hacer el gesto |
| Bajo rendimiento | Recolectar más datos (100+ muestras por letra) |

---

## 📈 Mejoras Futuras

- [ ] Soporte para múltiples gestos simultáneos
- [ ] Reconocimiento de movimientos dinámicos
- [ ] Interfaz gráfica mejorada
- [ ] Exportación a otros formatos (ONNX, TensorFlow)
- [ ] Base de datos de gestos expandida
- [ ] Traducción a lenguaje natural completo

---

## 👨‍💼 Autor

Proyecto desarrollado para la Universidad de las Fuerzas Armadas ESPE

---

## 📄 Licencia

Uso libre para propósitos educativos

---

## 📞 Soporte

Para dudas o problemas:
1. Verificar que todas las dependencias estén instaladas
2. Consultar la sección de "Solución de Problemas"
3. Revisar los logs de error en la consola

---

**Última actualización**: 2 de febrero de 2026  
**Versión**: 1.0
