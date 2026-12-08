"""
eye_state_classifier.py
Modulo encargado de importar el modelo CNN entrenado (modelo_fatiga_cnn.keras),
preprocesar las regiones de interes (ROI) de los ojos y ejecutar inferencia
en tiempo real para clasificar Ojos Cerrados vs. Ojos Abiertos.
"""

import json
import os
import time
from pathlib import Path
from typing import Any, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from tensorflow import keras

IMG_SIZE = 48
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "modelos" / "modelo_fatiga_cnn.keras"
DEFAULT_H5_PATH = Path(__file__).resolve().parents[2] / "modelos" / "modelo_fatiga_cnn.h5"
DEFAULT_META_PATH = Path(__file__).resolve().parents[2] / "modelos" / "model_metadata.json"

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def _obtener_img_size(modelo: keras.Model) -> int:
    shape = getattr(modelo, "input_shape", None)
    if shape and len(shape) >= 3 and shape[1]:
        return int(shape[1])
    return IMG_SIZE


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


def preprocesar_roi_ocular(roi_bgr: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """
    Convierte un recorte ocular (BGR o gris) al tensor normalizado (48, 48, 1)
    aplicando ecualizacion adaptativa CLAHE para robustez ante iluminacion.
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return np.zeros((img_size, img_size, 1), dtype=np.float32)

    if roi_bgr.ndim == 3:
        gris = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gris = roi_bgr

    eq = _CLAHE.apply(gris)
    resized = cv2.resize(eq, (img_size, img_size), interpolation=cv2.INTER_AREA)
    normalizado = resized.astype(np.float32) / 255.0
    return np.expand_dims(normalizado, axis=-1)


def extraer_roi_ojo_desde_landmarks(
    imagen_bgr: np.ndarray,
    puntos_ojo: list[list[int]],
    factor_margen: float = 0.22,
    roll_deg: float = 0.0,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
    """
    Recorta una caja cuadrada centrada en los landmarks del ojo con margen
    proporcional. Si la cabeza esta inclinada (|roll_deg| > 5), alinea
    horizontalmente el recorte para mantener consistencia con el MRL Eye Dataset.
    """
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


def predecir_estado_ojos(
    modelo: keras.Model,
    roi_derecho: Optional[np.ndarray],
    roi_izquierdo: Optional[np.ndarray],
    umbral_cerrado: float = 0.50,
) -> dict[str, Any]:
    """
    Ejecuta inferencia por lote de ambos ojos en la CNN y devuelve las
    probabilidades de cierre ocular, clasificacion booleana y latencia.
    """
    if roi_derecho is None and roi_izquierdo is None:
        return {
            "disponible": False,
            "prob_cerrado_der": 0.0,
            "prob_cerrado_izq": 0.0,
            "prob_cerrado_promedio": 0.0,
            "prob_abierto_promedio": 1.0,
            "ojo_der_cerrado": False,
            "ojo_izq_cerrado": False,
            "ambos_ojos_cerrados": False,
            "etiqueta": "sin_rostro",
            "latencia_ms": 0.0,
        }

    t0 = time.perf_counter()
    img_size = _obtener_img_size(modelo)
    lote = []
    idx_der = None
    idx_izq = None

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


def predecir_imagen_ocular_individual(
    modelo: keras.Model,
    imagen_bgr: np.ndarray,
    umbral_cerrado: float = 0.50,
) -> dict[str, Any]:
    """
    Clasifica directamente una imagen de un solo ojo (util para pruebas rapidas
    con imagenes del conjunto de pruebas MRL Eye en la interfaz de Escritorio).
    """
    t0 = time.perf_counter()
    img_size = _obtener_img_size(modelo)
    tensor = np.expand_dims(preprocesar_roi_ocular(imagen_bgr, img_size=img_size), axis=0)
    probs = modelo(tensor, training=False).numpy()[0]
    latencia_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    p_cerr = float(probs[0])
    p_abie = float(probs[1])
    cerrado = p_cerr >= umbral_cerrado

    return {
        "disponible": True,
        "modo": "roi_ocular_directo",
        "prob_cerrado": round(p_cerr, 4),
        "prob_abierto": round(p_abie, 4),
        "clase_predicha": "ojos_cerrados" if cerrado else "ojos_abiertos",
        "etiqueta_legible": "Ojos Cerrados (Fatiga)" if cerrado else "Ojos Abiertos (Alerta)",
        "confianza_pct": round(max(p_cerr, p_abie) * 100.0, 2),
        "latencia_ms": latencia_ms,
    }


class EyeStateCNNClassifier:
    """Envoltorio orientado a objetos para gestionar el modelo CNN en la aplicacion."""

    _shared_model: Optional[keras.Model] = None
    _shared_meta: dict[str, Any] = {}

    def __init__(self, ruta_modelo: Optional[str | Path] = None, umbral_cerrado: float = 0.50):
        self.umbral_cerrado = umbral_cerrado
        if EyeStateCNNClassifier._shared_model is None or ruta_modelo is not None:
            modelo, meta = cargar_modelo_cnn(ruta_modelo)
            if ruta_modelo is None:
                EyeStateCNNClassifier._shared_model = modelo
                EyeStateCNNClassifier._shared_meta = meta
            self.modelo = modelo
            self.metadata = meta
        else:
            self.modelo = EyeStateCNNClassifier._shared_model
            self.metadata = EyeStateCNNClassifier._shared_meta

    def classify_eyes(
        self,
        roi_derecho: Optional[np.ndarray],
        roi_izquierdo: Optional[np.ndarray],
    ) -> dict[str, Any]:
        return predecir_estado_ojos(
            self.modelo,
            roi_derecho,
            roi_izquierdo,
            umbral_cerrado=self.umbral_cerrado,
        )

    def classify_single_eye(self, imagen_bgr: np.ndarray) -> dict[str, Any]:
        return predecir_imagen_ocular_individual(
            self.modelo,
            imagen_bgr,
            umbral_cerrado=self.umbral_cerrado,
        )
