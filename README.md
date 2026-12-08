# DriveGuard CNN — Sistema de Detección de Fatiga en Conductores con Redes Neuronales Convolucionales

**Grupo:** `7°A` · **Carrera/Materia:** `TIID — Unidad 3` · **Equipo:** `Equipo 2` · **Entregable:** `7A-TIID-U3-Equipo2_v1.zip`

Aplicación de **Escritorio nativa (`PySide6`)** basada en una **Red Neuronal Convolucional (CNN) diseñada y entrenada desde cero (`FatigueEyeCNN`)** en TensorFlow/Keras sobre el **MRL Eye Dataset completo oficial (84,898 imágenes reales de 37 sujetos)**, integrada con extracción de puntos clave faciales y manuales (**MediaPipe Tasks Vision 1.2**) para detectar en tiempo real signos de fatiga y somnolencia al volante (parpadeos, **microsueños**, bostezos, cabeceos y frotamiento de ojos), disparando alertas visuales y una alerta de voz neuronal cálida en español (**`"¡Oye, levántate! Mantén los ojos en el camino."`**).

---

## Estructura del Proyecto

Conforme a los lineamientos de organización, el código de la aplicación y el flujo de creación/entrenamiento del modelo están separados en carpetas independientes, mientras que el repositorio de imágenes (`dataset_imagenes/`, 84,898 imágenes, `312.99 MB`) se entrega fuera del archivo `.zip`:

```text
deteccion-de-fatiga-en-conductores/
├── aplicacion/                       # Código de la Aplicación de Escritorio y modelo exportado (< 250 MB)
│   ├── desktop_app.py                # Aplicación de Escritorio nativa en PySide6 (cámara, imagen local y voz)
│   ├── alerts/
│   │   └── levantate.wav             # Alerta de voz neuronal cálida (es-MX-DaliaNeural, 24 kHz)
│   ├── drowsiness_processor/
│   │   ├── cnn_model/
│   │   │   └── eye_state_classifier.py   # Importación, preprocesamiento CLAHE e inferencia CNN
│   │   ├── extract_points/           # FaceLandmarker (478 pts) y HandLandmarker (21 pts)
│   │   ├── data_processing/          # Cálculo de distancias faciales y manuales
│   │   ├── drowsiness_features/      # Lógica temporal de microsueño (CNN), parpadeo, bostezo, cabeceo y frotar ojo
│   │   ├── visualization/            # Renderizado de cajas ROI CNN y HUD en español
│   │   ├── reports/                  # Generación de reportes CSV y JSON
│   │   └── main.py                   # Orquestador DrowsinessDetectionSystem
│   └── modelos/
│       ├── modelo_fatiga_cnn.keras   # Modelo CNN exportado (2.46 MB)
│       ├── modelo_fatiga_cnn.h5      # Respaldo HDF5 (2.47 MB)
│       ├── model_metadata.json       # Metadatos e hiperparámetros del modelo
│       ├── face_landmarker.task      # Modelo MediaPipe FaceLandmarker (3.58 MB)
│       └── hand_landmarker.task      # Modelo MediaPipe HandLandmarker (7.46 MB)
├── modelo_cnn/                       # Creación, entrenamiento, evaluación, gráficas y exportación de la CNN
│   ├── 01_preparar_dataset.py        # Descarga y partición Train/Val/Test de 84,898 imgs sin fuga de sujetos
│   ├── 02_entrenar_cnn.py            # Diseño de FatigueEyeCNN, entrenamiento y exportación (.keras / .h5)
│   ├── 03_evaluar_cnn.py             # Pruebas en 12,599 imgs inéditas y generación de gráficas
│   ├── 04_generar_diagramas.py       # Generación de diagramas de arquitectura y flujo de operación
│   ├── entrenamiento_cnn.ipynb       # Jupyter Notebook reproducible del pipeline CNN
│   ├── graficas/                     # Gráficas de épocas-error, precisión, matriz de confusión, ROC y diagramas
│   └── resultados/                   # training_history.csv, test_metrics.json, model_summary.txt
├── presentacion/                     # Presentación ejecutiva del caso (diapositivas en PDF)
│   └── Presentacion_Deteccion_Fatiga_CNN.pdf
├── requirements.txt                  # Dependencias con versiones exactas
└── README.md                         # Documentación técnica completa

../dataset_imagenes/                  # Repositorio completo de imágenes (84,898 imgs, 312.99 MB) fuera del .zip
├── train/       (58,971 imágenes · 25 sujetos)
├── validation/  (13,328 imágenes · 5 sujetos inéditos)
└── test/        (12,599 imágenes · 7 sujetos inéditos)
```

---

## 3.1 Descripción de la problemática y de la aplicación

### Problemática identificada
La **fatiga y somnolencia al conducir** constituyen una de las principales causas de siniestros viales graves en carreteras urbanas, transporte de carga y traslados nocturnos. Un **microsueño** de apenas **1.5 a 3 segundos** a 100 km/h implica recorrer entre **42 y 83 metros completamente a ciegas**, anulando la capacidad de reacción del conductor ante obstáculos, curvas o cambios de carril.

La fatiga se manifiesta progresivamente mediante señales visuales detectables en el rostro:
- **Cierre prolongado de párpados y microsueños** (indicador crítico de riesgo inminente).
- **Incremento en la frecuencia de parpadeo**, **bostezos prolongados**, **cabeceo** (inclinación descendente de la cabeza) y **frotamiento frecuente de ojos**.

### Evolución y propuesta de la aplicación (`DriveGuard CNN`)
El repositorio base original (`deteccion-de-fatiga-en-conductores`) **no entrenaba ninguna Red Neuronal Convolucional propia**, dependiendo únicamente de reglas geométricas fijas sobre puntos de MediaPipe (sensibles a lentes, iluminación baja o anatomía ocular) y limitado a Python 3.11.

**DriveGuard CNN** supera esas limitaciones mediante:
1. Una **Red Neuronal Convolucional propia (`FatigueEyeCNN`)** entrenada sobre las **84,898 imágenes reales** del **MRL Eye Dataset completo oficial** (incluyendo `24,001` imágenes con lentes y `53,630` en iluminación baja), alcanzando **97.56% de precisión**, **`0.0675` de error** y **ROC-AUC de `0.9977`** sobre **12,599 imágenes completamente inéditas** de **7 personas nunca vistas**.
2. Un **motor híbrido multimodal** modernizado para **Python 3.13** que integra la inferencia en tiempo real de `FatigueEyeCNN` (~`13–15 ms/frame` en CPU) con MediaPipe Tasks Vision 1.2 (478 puntos faciales + 21 puntos de manos) para detectar **microsueños (≥ 1.0 s)**, **parpadeos**, **bostezos (≥ 1.5 s)**, **cabeceos (≥ 1.0 s)** y **frotar ojos (≥ 0.6 s)**.
3. Una **Aplicación de Escritorio nativa (`aplicacion/desktop_app.py` en PySide6)** que funciona de forma local y directa en Windows sin navegador ni servidores externos: incluye selector de cámara (`Laptop`, `Externa`, `Camo Studio`), vista dual en tiempo real (video anotado con cajas ROI + malla facial HUD), barra de probabilidad CNN en vivo, botón **"Analizar Imagen (CNN)"** para probar fotografías locales, botón **"Probar Voz"** y alerta sonora cálida pre-renderizada (`alerts/levantate.wav`).

---

## 3.2 Herramientas, librerías y Frameworks empleados

| Herramienta / Librería | Versión | Categoría | Propósito en el proyecto |
| :--- | :--- | :--- | :--- |
| **Python** | `3.13.7` | Lenguaje | Desarrollo del pipeline de entrenamiento CNN, visión por computadora y aplicación de escritorio. |
| **TensorFlow** | `2.21.0` | Deep Learning | Motor de cómputo tensorial, pipelines `tf.data` y ejecución de inferencia del modelo CNN. |
| **Keras** | `3.15.1` | Deep Learning | Diseño de capas de `FatigueEyeCNN`, entrenamiento (`fit`), callbacks y exportación `.keras` / `.h5`. |
| **OpenCV (`opencv-python` / `contrib`)** | `5.1.0.95` | Visión por Computadora | Captura de cámara, conversión a grises, ecualización adaptativa **CLAHE**, recorte de ROIs y dibujo del HUD. |
| **MediaPipe** | `1.2.3` | Visión por Computadora | Extracción de 478 landmarks faciales (`FaceLandmarker`) y 21 landmarks de manos (`HandLandmarker`). |
| **NumPy** | `2.5.3` | Cómputo Numérico | Manipulación de tensores de imagen, normalización `[0, 1]` y cálculo de distancias euclidianas. |
| **Scikit-learn** | `1.9.1` | Evaluación ML | Matriz de confusión, precisión, recall, F1-score y curva ROC-AUC sobre las 12,599 imágenes de prueba. |
| **Matplotlib** | `3.11.2` | Visualización | Gráficas de **épocas vs. magnitud de error**, precisión, curva ROC, galería de pruebas y diagramas técnicos. |
| **Seaborn** | `0.13.2` | Visualización | Renderizado estilizado de la matriz de confusión con conteos y porcentajes. |
| **Pandas** | `3.0.6` | Datos | Lectura y análisis del historial de entrenamiento (`training_history.csv`). |
| **Pillow** | `12.3.0` | Imágenes | Soporte auxiliar de lectura y manipulación de imágenes. |
| **PySide6 (`PySide6_Essentials`)** | `6.12.0` | App de Escritorio | Interfaz gráfica nativa de escritorio (`aplicacion/desktop_app.py`). |
| **sounddevice** | `0.5.6` | Audio | Reproducción de baja latencia de la alerta sonora cálida (`aplicacion/alerts/levantate.wav`). |
| **Jupyter Notebook** | `7.6.3` | Documentación / ML | Cuaderno interactivo reproducible (`modelo_cnn/entrenamiento_cnn.ipynb`). |
| **Google NotebookLM** | Web | Presentación | Generación de las diapositivas ejecutivas en PDF (`presentacion/Presentacion_Deteccion_Fatiga_CNN.pdf`). |

---

## 3.3 Descripción del modelo CNN (`FatigueEyeCNN`)

### Cantidad de datos de entrenamiento, validación y pruebas
Se utilizó el **MRL Eye Dataset completo oficial** (Media Research Lab, VSB Technical University of Ostrava — `mrlEyes_2018_01.zip`), conformado por **84,898 imágenes reales** de ojos humanos de **37 sujetos distintos** en condiciones realistas de conducción (`24,001` con lentes, `60,897` sin lentes, `53,630` con iluminación baja y `31,268` con iluminación alta).

Para garantizar cero fuga de identidad (*zero subject leakage*) y medir generalización real frente a conductores completamente desconocidos, los 37 sujetos se dividieron en particiones **estrictamente disjuntas por sujeto**:

| Partición | Imágenes totales | Porcentaje | `ojos_cerrados` (Clase 0) | `ojos_abiertos` (Clase 1) | Sujetos distintos (disjuntos) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Entrenamiento (`train`)** | **58,971** | 69.46% | 29,267 | 29,704 | 25 sujetos |
| **Validación (`validation`)** | **13,328** | 15.70% | 6,430 | 6,898 | 5 sujetos inéditos |
| **Pruebas (`test`)** | **12,599** | 14.84% | 6,249 | 6,350 | 7 sujetos inéditos |
| **Total** | **84,898** | **100.00%** | **41,946** | **42,952** | **37 sujetos** |

Durante el entrenamiento se aplicó **Data Augmentation** en línea (*flip horizontal*, rotación `±6%`, zoom `±10%`, traslación `±6%` y variación de contraste `±20%`), además de ecualización local **CLAHE** (`clipLimit=2.0`, `tileGridSize=4×4`) y normalización `[0, 1]`.

---

### Diseño de la CNN (Diagrama de capas)

La arquitectura **`FatigueEyeCNN`** está diseñada con **4 bloques convolucionales progresivos** (`24 → 48 → 96 → 160` filtros `3×3`), `BatchNormalization`, activación `ReLU`, `MaxPooling2D`, regularización `Dropout`, `GlobalAveragePooling2D` y un cabezal denso con salida `Softmax` de 2 clases (**207,546 parámetros totales**, `206,698` entrenables, peso final de solo **2.46 MB** en formato `.keras`):

![Diagrama de Capas de FatigueEyeCNN](modelo_cnn/graficas/diagrama_arquitectura_cnn.png)

```mermaid
flowchart LR
    IN["Entrada\n48×48×1\n(Gris + CLAHE)"]
    B1["Bloque Conv 1\nConv2D(24, 3×3)\nBN + ReLU\nMaxPool(2×2) + Drop(0.15)\n→ 24×24×24"]
    B2["Bloque Conv 2\nConv2D(48, 3×3)\nBN + ReLU\nMaxPool(2×2) + Drop(0.20)\n→ 12×12×48"]
    B3["Bloque Conv 3\nConv2D(96, 3×3)\nBN + ReLU\nMaxPool(2×2) + Drop(0.25)\n→ 6×6×96"]
    B4["Bloque Conv 4\nConv2D(160, 3×3)\nBN + ReLU\nGlobalAvgPool2D\n→ Vector(160)"]
    FC["Cabezal Denso\nDense(96)\nBN + ReLU\nDrop(0.35)\n→ Vector(96)"]
    OUT["Salida Softmax\nDense(2, Softmax)\n[0] Ojos Cerrados\n[1] Ojos Abiertos"]

    IN --> B1 --> B2 --> B3 --> B4 --> FC --> OUT
```

| Bloque / Capa | Tipo de Capa | Forma de Salida | Parámetros | Función principal |
| :--- | :--- | :---: | :---: | :--- |
| `entrada_ojo_48x48` | `InputLayer` | `(None, 48, 48, 1)` | 0 | Recibe el recorte ocular en escala de grises normalizado `[0, 1]`. |
| **Bloque Conv 1** | `Conv2D(24, 3×3)` + `BN` + `ReLU` + `MaxPool(2×2)` + `Drop(0.15)` | `(None, 24, 24, 24)` | 312 | Detecta bordes locales, pestañas y contorno inicial de párpados. |
| **Bloque Conv 2** | `Conv2D(48, 3×3)` + `BN` + `ReLU` + `MaxPool(2×2)` + `Drop(0.20)` | `(None, 12, 12, 48)` | 10,560 | Extrae texturas intermedias: curvatura palpebral y contraste esclerótica-iris. |
| **Bloque Conv 3** | `Conv2D(96, 3×3)` + `BN` + `ReLU` + `MaxPool(2×2)` + `Drop(0.25)` | `(None, 6, 6, 96)` | 41,856 | Modela patrones globales de apertura ocular, presencia de iris y reflejos en lentes. |
| **Bloque Conv 4** | `Conv2D(160, 3×3)` + `BN` + `ReLU` + `GlobalAveragePooling2D` | `(None, 160)` | 138,880 | Genera representación semántica compacta invariante a desplazamientos. |
| **Cabezal Denso** | `Dense(96)` + `BN` + `ReLU` + `Dropout(0.35)` | `(None, 96)` | 15,744 | Combinación no lineal de características con regularización anti-sobreajuste. |
| `salida_softmax` | `Dense(2, activation="softmax")` | `(None, 2)` | 194 | Probabilidades `P(Ojos Cerrados)` y `P(Ojos Abiertos)`. |
| **Total** | — | — | **207,546** | **Modelo ultraligero (2.46 MB en `.keras`, ~13–15 ms/frame en CPU).** |

---

### Épocas de entrenamiento, gráficas Épocas–Magnitud de Error y resultados de pruebas

- **Configuración de entrenamiento:** Hasta `18` épocas sobre **58,971 imágenes** (`461` lotes/época, `batch_size = 128`), optimizador `Adam` (`lr = 1.2e-3`), función de pérdida `SparseCategoricalCrossentropy`, reducción adaptativa de tasa de aprendizaje (`ReduceLROnPlateau`) y parada temprana (`EarlyStopping`, paciencia `6`, restaurando los mejores pesos).
- **Convergencia:** El modelo entrenó **17 épocas** en `1,097.96 s` (CPU), logrando su óptimo generalizado en la **época 11** con:
  - **Error de Entrenamiento (`train_loss`):** `0.09363` · **Precisión (`train_accuracy`):** `97.10%`
  - **Error de Validación (`val_loss`):** `0.16336` · **Precisión (`val_accuracy`):** `94.22%` (en `13,328` imágenes de `5` sujetos inéditos)

#### Relación Épocas vs. Magnitud de Error (Función de Pérdida)
![Relación Épocas vs. Magnitud de Error](modelo_cnn/graficas/epocas_vs_error.png)

#### Curvas completas de Aprendizaje (Error y Precisión)
![Curvas de Entrenamiento Completas](modelo_cnn/graficas/curvas_entrenamiento_completas.png)

#### Resultados en el Conjunto de Pruebas Inédito (`12,599` imágenes de `7` sujetos nunca vistos)

| Métrica de Evaluación (Test Inédito) | Valor Obtenido |
| :--- | :---: |
| **Imágenes evaluadas (no usadas en entrenamiento ni validación)** | **12,599** (`6,249` cerrados · `6,350` abiertos) |
| **Magnitud de Error (`Test Loss`)** | **0.06747** |
| **Precisión Global (`Test Accuracy`)** | **97.56%** (`12,291 / 12,599` aciertos) |
| **Precisión / Recall / F1 — `ojos_cerrados` (Fatiga)** | `97.32%` / `97.76%` / `97.54%` |
| **Precisión / Recall / F1 — `ojos_abiertos` (Alerta)** | `97.79%` / `97.35%` / `97.57%` |
| **ROC-AUC (Detección de Fatiga)** | **0.9977** |
| **Latencia de inferencia (2 ojos / frame en CPU)** | **13.21 ms** (~75 FPS teóricos) |

| Matriz de Confusión (12,599 pruebas) | Curva ROC (12,599 pruebas) |
| :---: | :---: |
| ![Matriz de Confusión](modelo_cnn/graficas/matriz_confusion_pruebas.png) | ![Curva ROC](modelo_cnn/graficas/curva_roc_pruebas.png) |

#### Galería de Pruebas en Imágenes Inéditas (incluyendo sujetos con lentes y reflejos)
![Ejemplos de Predicciones en Test](modelo_cnn/graficas/ejemplos_predicciones_test.png)

---

### Proceso de importación del modelo

El modelo entrenado se exportó en formato nativo **Keras 3** (`aplicacion/modelos/modelo_fatiga_cnn.keras`, `2.46 MB`) y en formato **HDF5** (`modelo_fatiga_cnn.h5`, `2.47 MB`) junto con `model_metadata.json`. Al abrir la aplicación de escritorio, el modelo se importa una sola vez en memoria compartida (*singleton*), detecta automáticamente su dimensión de entrada (`48×48×1`) y realiza un calentamiento (*warmup*) para eliminar la latencia del primer frame:

```mermaid
flowchart LR
    A["Archivo exportado\nmodelo_fatiga_cnn.keras\n(2.46 MB · respaldo .h5)"] --> B["keras.models.load_model()\ncompile=False"]
    B --> C["Inferencia Warmup\ntensor (2, 48, 48, 1)"]
    A2["model_metadata.json\nclases e hiperparámetros"] --> D["Instancia lista en memoria\n(EyeStateCNNClassifier)"]
    C --> D
```

**Bloque de código — Función de importación del modelo (`aplicacion/drowsiness_processor/cnn_model/eye_state_classifier.py`):**

```python
def cargar_modelo_cnn(ruta_modelo: Optional[str | Path] = None) -> Tuple[keras.Model, dict]:
    """
    Importa desde disco el modelo CNN entrenado (.keras o respaldo .h5)
    junto con sus metadatos JSON y realiza un warmup inicial para baja latencia.
    """
    path = Path(ruta_modelo) if ruta_modelo else DEFAULT_MODEL_PATH
    if not path.exists() and DEFAULT_H5_PATH.exists():
        path = DEFAULT_H5_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontro el modelo CNN exportado en {path}. "
            "Ejecute primero modelo_cnn/02_entrenar_cnn.py."
        )

    modelo = keras.models.load_model(str(path), compile=False)
    img_size = _obtener_img_size(modelo)

    # Warmup para compilar el grafo de inferencia en la primera ejecucion
    dummy = np.zeros((2, img_size, img_size, 1), dtype=np.float32)
    _ = modelo(dummy, training=False)

    metadata: dict[str, Any] = {
        "nombre_modelo": "FatigueEyeCNN",
        "clases": ["ojos_cerrados", "ojos_abiertos"],
        "input_shape": [img_size, img_size, 1],
        "ruta_cargada": str(path),
    }
    meta_path = path.parent / "model_metadata.json"
    if not meta_path.exists():
        meta_path = DEFAULT_META_PATH
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
            metadata["ruta_cargada"] = str(path)

    return modelo, metadata
```

---

### Proceso de funcionamiento (desde la captura de imagen hasta la visualización del resultado)

![Flujo de Funcionamiento de la Aplicación](modelo_cnn/graficas/diagrama_flujo_aplicacion.png)

```mermaid
flowchart TD
    C["1. Captura de Imagen\n(Cámara Web OpenCV o Imagen local desde disco)"]
    M["2. Detección Facial y Manual\n(MediaPipe FaceLandmarker 478 pts + HandLandmarker 21 pts)"]
    R["3. Recorte de ROI Ocular\n(Ojo Derecho e Izquierdo con margen 22%)"]
    P["4. Preprocesamiento\n(Grises → CLAHE 4×4 → Resize 48×48 → Norm [0,1])"]
    I["5. Inferencia por Lote en FatigueEyeCNN\n(Batch 2×48×48×1 → P(Cerrado), P(Abierto) en ~13.2 ms)"]
    T["6. Motor Temporal de Fatiga\n(Parpadeo, Microsueño ≥1.0s, Bostezo ≥1.5s, Cabeceo ≥1.0s, Frotar ojo ≥0.6s)"]
    V["7. Visualización PySide6 + Alerta Sonora\n(Cajas ROI, Malla HUD, Voz cálida WAV y Reportes CSV/JSON)"]

    C --> M --> R --> P --> I --> T --> V
```

**Bloques de código — Funciones clave del flujo (solo funciones):**

#### 1) Extracción de ROI ocular desde landmarks faciales (`eye_state_classifier.py`)
```python
def extraer_roi_ojo_desde_landmarks(
    imagen_bgr: np.ndarray,
    puntos_ojo: list[list[int]],
    factor_margen: float = 0.22,
    roll_deg: float = 0.0,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    if not puntos_ojo or imagen_bgr is None or imagen_bgr.size == 0:
        return None, None

    h_img, w_img = imagen_bgr.shape[:2]
    xs = [p[0] for p in puntos_ojo]
    ys = [p[1] for p in puntos_ojo]

    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    ancho = max(max(xs) - min(xs), 12)
    alto = max(max(ys) - min(ys), 10)
    lado = max(ancho * (1.0 + factor_margen), alto * 2.4, 28.0)

    mitad = lado / 2.0
    x1 = max(0, int(round(cx - mitad)))
    y1 = max(0, int(round(cy - mitad)))
    x2 = min(w_img, int(round(cx + mitad)))
    y2 = min(h_img, int(round(cy + mitad)))

    if (x2 - x1) < 10 or (y2 - y1) < 10:
        return None, None

    if abs(roll_deg) >= 5.0:
        lado_int = max(16, int(round(lado)))
        rot_m = cv2.getRotationMatrix2D((cx, cy), roll_deg, 1.0)
        rot_m[0, 2] += (lado_int / 2.0) - cx
        rot_m[1, 2] += (lado_int / 2.0) - cy
        roi = cv2.warpAffine(
            imagen_bgr,
            rot_m,
            (lado_int, lado_int),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        roi = imagen_bgr[y1:y2, x1:x2]
    return roi, (x1, y1, x2, y2)
```

#### 2) Preprocesamiento CLAHE + Normalización (`eye_state_classifier.py`)
```python
def preprocesar_roi_ocular(roi_bgr: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros((img_size, img_size, 1), dtype=np.float32)

    gris = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr
    eq = _CLAHE.apply(gris)
    resized = cv2.resize(eq, (img_size, img_size), interpolation=cv2.INTER_AREA)
    normalizado = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalizado, axis=-1)
```

#### 3) Inferencia de ambos ojos con la CNN (`eye_state_classifier.py`)
```python
def predecir_estado_ojos(
    modelo: keras.Model,
    roi_derecho: Optional[np.ndarray],
    roi_izquierdo: Optional[np.ndarray],
    umbral_cerrado: float = 0.50,
) -> dict[str, Any]:
    if roi_derecho is None and roi_izquierdo is None:
        return {"disponible": False, "ambos_ojos_cerrados": False, "etiqueta": "sin_rostro"}

    t0 = time.perf_counter()
    img_size = _obtener_img_size(modelo)
    lote, idx_der, idx_izq = [], None, None
    if roi_derecho is not None:
        idx_der = len(lote)
        lote.append(preprocesar_roi_ocular(roi_derecho, img_size=img_size))
    if roi_izquierdo is not None:
        idx_izq = len(lote)
        lote.append(preprocesar_roi_ocular(roi_izquierdo, img_size=img_size))

    tensor_lote = np.stack(lote, axis=0)
    probs = modelo(tensor_lote, training=False).numpy()
    latencia_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    p_cerr_der = float(probs[idx_der, 0]) if idx_der is not None else float(probs[idx_izq, 0])
    p_cerr_izq = float(probs[idx_izq, 0]) if idx_izq is not None else float(probs[idx_der, 0])
    p_cerr_prom = (p_cerr_der + p_cerr_izq) / 2.0

    der_cerrado = p_cerr_der >= umbral_cerrado
    izq_cerrado = p_cerr_izq >= umbral_cerrado
    ambos_cerrados = (der_cerrado and izq_cerrado) or (p_cerr_prom >= (umbral_cerrado + 0.12))

    return {
        "disponible": True,
        "prob_cerrado_der": round(p_cerr_der, 4),
        "prob_cerrado_izq": round(p_cerr_izq, 4),
        "prob_cerrado_promedio": round(p_cerr_prom, 4),
        "prob_abierto_promedio": round(1.0 - p_cerr_prom, 4),
        "ojo_der_cerrado": bool(der_cerrado),
        "ojo_izq_cerrado": bool(izq_cerrado),
        "ambos_ojos_cerrados": bool(ambos_cerrados),
        "etiqueta": "ojos_cerrados" if ambos_cerrados else "ojos_abiertos",
        "latencia_ms": latencia_ms,
    }
```

#### 4) Procesamiento completo de cada frame hasta visualización y reportes (`drowsiness_processor/main.py`)
```python
def frame_processing(self, face_image: np.ndarray):
    annotated = face_image.copy()
    key_points, control_process, sketch = self.points_extractor.process(face_image)

    if control_process:
        eyes_dict = key_points.get("eyes", {})
        roll_deg = float(eyes_dict.get("roll_deg", 0.0))
        roi_der, box_der = extraer_roi_ojo_desde_landmarks(
            face_image, eyes_dict.get("right_contour", []), roll_deg=roll_deg
        )
        roi_izq, box_izq = extraer_roi_ojo_desde_landmarks(
            face_image, eyes_dict.get("left_contour", []), roll_deg=roll_deg
        )

        cnn_result = self.cnn_classifier.classify_eyes(roi_der, roi_izq)

        points_processed = self.points_processing.main(key_points)
        drowsiness_features = self.features_processing.main(points_processed, cnn_result=cnn_result)

        fm_state = drowsiness_features.get("flicker_and_micro_sleep") or {}
        eyes_closed_fused = bool(fm_state.get("eyes_closed", False))
        ear_avg = float(eyes_dict.get("ear_avg", 0.30))
        ear_score = max(0.0, min(1.0, (0.265 - ear_avg) / 0.095))
        p_cnn = float(cnn_result.get("prob_cerrado_promedio", 0.0))
        prob_combinada = max(p_cnn, ear_score) if eyes_closed_fused else min(p_cnn, max(ear_score, p_cnn * 0.6))
        cnn_result["ambos_ojos_cerrados_fusion"] = eyes_closed_fused
        cnn_result["prob_cierre_combinada"] = round(prob_combinada, 4)

        sketch = self.visualizer.visualize_all_reports(sketch, drowsiness_features, box_der, box_izq)
        annotated = self.visualizer.visualize_all_reports(annotated, drowsiness_features, box_der, box_izq)

        self.reports.main(drowsiness_features)
        self.json_report = self.reports.generate_json_report(drowsiness_features)
        self.last_telemetry = self.build_realtime_telemetry(True, drowsiness_features, cnn_result)
    else:
        self.visualizer.draw_report_text(
            annotated,
            "Sin rostro detectado - Acerquese a la camara",
            (16, 34),
            (0, 210, 255),
            scale=0.6,
        )
        self.last_telemetry = self.build_realtime_telemetry(False, None, None)

    self.last_annotated = annotated
    return face_image, sketch, self.json_report
```

---

## 3.4 Indicaciones para ejecutar la aplicación y cómo utilizarla

### 1. Instalación de dependencias
Requisitos previos: **Python 3.13** (compatible también con Python 3.11/3.12) en Windows.

```powershell
# 1. Crear y activar entorno virtual (recomendado)
python -m venv venv
.\venv\Scripts\activate

# 2. Instalar librerías desde requirements.txt
pip install -r requirements.txt
```

### 2. Ejecutar la Aplicación de Escritorio (`PySide6`)
```powershell
cd aplicacion
python desktop_app.py
```

#### Cómo utilizar la Aplicación de Escritorio:
1. **Seleccionar cámara:** la aplicación detecta automáticamente las cámaras disponibles (laptop, externa o **Camo Studio**) y selecciona la cámara HD; haga clic en **`Iniciar Cámara + CNN`**.
2. **Monitoreo en vivo:**
   - A la izquierda verá el video en tiempo real con las cajas oculares en verde (`Abierto`) o rojo (`Cerrado`) y la probabilidad de la CNN.
   - A la derecha verá la malla facial de 478 puntos con el HUD de conteos (`Parpadeos`, `Microsueños`, `Bostezos`, `Cabeceos` y `Frotar ojos`).
   - Un parpadeo breve (~0.1–0.4 s) solo suma `+1 parpadeo`; mantener ambos ojos cerrados o la cabeza inclinada **≥ 1.0 segundo** (con periodo de gracia de `0.20 s`) activa el banner rojo de **Alerta Crítica** y reproduce la voz cálida **`"¡Levántate!"`**.
3. **Analizar una imagen desde disco:** haga clic en **`Analizar Imagen (CNN)`** para seleccionar una fotografía de rostro o un recorte ocular del conjunto `test/` y ver la clasificación, probabilidad y latencia en milisegundos.
4. **Probar alerta sonora:** haga clic en **`Probar Voz`** para verificar la salida de audio (`alerts/levantate.wav`).
5. **Detener:** haga clic en **`Detener`** para finalizar la sesión y liberar la cámara.

### 3. *(Opcional)* Reproducir el entrenamiento y evaluación sobre las 84,898 imágenes
```powershell
cd modelo_cnn
python 01_preparar_dataset.py
python 02_entrenar_cnn.py
python 03_evaluar_cnn.py
python 04_generar_diagramas.py
```
También puede abrir y ejecutar paso a paso **`modelo_cnn/entrenamiento_cnn.ipynb`**.
