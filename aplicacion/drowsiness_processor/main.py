"""
drowsiness_processor/main.py
Orquestador principal del sistema de deteccion de fatiga en conductores.
Combina la extraccion facial/manual (MediaPipe Tasks), la clasificacion del
estado ocular con la Red Neuronal Convolucional propia (FatigueEyeCNN),
el analisis temporal de eventos y la generacion de visualizacion y telemetria.
"""

import base64
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from drowsiness_processor.cnn_model.eye_state_classifier import (
    EyeStateCNNClassifier,
    extraer_roi_ojo_desde_landmarks,
)
from drowsiness_processor.data_processing.main import PointsProcessing
from drowsiness_processor.drowsiness_features.processing import FeaturesDrowsinessProcessing
from drowsiness_processor.extract_points.point_extractor import PointsExtractor
from drowsiness_processor.reports.main import DrowsinessReports
from drowsiness_processor.visualization.main import ReportVisualizer


class DrowsinessDetectionSystem:
    def __init__(self, model_path: Optional[str | Path] = None):
        self.points_extractor = PointsExtractor()
        self.points_processing = PointsProcessing()
        self.features_processing = FeaturesDrowsinessProcessing()
        self.cnn_classifier = EyeStateCNNClassifier(ruta_modelo=model_path)
        self.visualizer = ReportVisualizer()

        reports_dir = Path(__file__).resolve().parent / "reports" / "august"
        reports_dir.mkdir(parents=True, exist_ok=True)
        self.reports = DrowsinessReports(str(reports_dir / "drowsiness_report.csv"))

        self.json_report: str = "{}"
        self.last_telemetry: dict[str, Any] = {}
        self.last_annotated: Optional[np.ndarray] = None

    def reset_counters(self):
        """Reinicia contadores de sesion para una nueva prueba de conduccion."""
        self.features_processing = FeaturesDrowsinessProcessing()

    def run_bytes(self, picture_bytes: bytes):
        picture = cv2.imdecode(np.frombuffer(picture_bytes, np.uint8), cv2.IMREAD_COLOR)
        if picture is None:
            empty = np.zeros((480, 640, 3), dtype=np.uint8)
            return empty, empty, "{}"
        return self.frame_processing(picture)

    def run(self, picture_base64: str):
        picture_bytes = base64.b64decode(picture_base64)
        return self.run_bytes(picture_bytes)

    def _calcular_nivel_fatiga(self, features_data: Optional[dict], cnn_data: dict) -> str:
        if not features_data:
            return "sin_rostro"
        fm = features_data.get("flicker_and_micro_sleep") or {}
        pitch = features_data.get("pitch") or {}
        yawn = features_data.get("yawn") or {}

        if (
            fm.get("micro_sleep_event")
            or (fm.get("eyes_closed") and fm.get("closed_duration_current", 0) >= 1.0)
            or pitch.get("pitch_event")
            or (pitch.get("head_down") and pitch.get("head_down_duration_current", 0) >= 1.0)
        ):
            return "alerta_critica"
        if fm.get("micro_sleep_count", 0) >= 1 or pitch.get("pitch_count", 0) >= 1:
            return "fatiga_alta"
        if cnn_data.get("ambos_ojos_cerrados") or yawn.get("mouth_open") or pitch.get("head_down"):
            return "precaucion"
        return "alerta_normal"

    def build_realtime_telemetry(
        self,
        face_detected: bool,
        features_data: Optional[dict],
        cnn_data: Optional[dict] = None,
    ) -> dict[str, Any]:
        timestamp = datetime.now().isoformat()
        cnn = cnn_data or {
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

        if not face_detected or features_data is None:
            estimators = self.features_processing.features_drowsiness
            eye_rub_1 = estimators["eye_rub_first_hand"]
            eye_rub_2 = estimators["eye_rub_second_hand"]
            flicker_est = estimators["flicker_and_micro_sleep"]
            pitch_est = estimators["pitch"]
            yawn_est = estimators["yawn"]
            return {
                "timestamp": timestamp,
                "rostro_detectado": False,
                "nivel_fatiga": "sin_rostro",
                "cnn": cnn,
                "metricas": {
                    "frotar_ojo_mano_1": {
                        "conteo": eye_rub_1.eye_rub_counter_right.eye_rub_count + eye_rub_1.eye_rub_counter_left.eye_rub_count,
                        "activo": False,
                        "lado": None,
                        "duraciones": eye_rub_1.eye_rub_counter_right.get_durations() + eye_rub_1.eye_rub_counter_left.get_durations(),
                    },
                    "frotar_ojo_mano_2": {
                        "conteo": eye_rub_2.eye_rub_counter_right.eye_rub_count + eye_rub_2.eye_rub_counter_left.eye_rub_count,
                        "activo": False,
                        "lado": None,
                        "duraciones": eye_rub_2.eye_rub_counter_right.get_durations() + eye_rub_2.eye_rub_counter_left.get_durations(),
                    },
                    "parpadeo": {
                        "conteo": flicker_est.flicker_counter.flicker_count,
                        "ojos_cerrados": False,
                    },
                    "microsueno": {
                        "conteo": flicker_est.micro_sleep_counter.micro_sleep_count,
                        "alerta": flicker_est.micro_sleep_counter.micro_sleep_count >= 1,
                        "duraciones": flicker_est.micro_sleep_counter.get_durations(),
                    },
                    "cabeceo": {
                        "conteo": pitch_est.pitch_counter.pitch_count,
                        "cabeza_abajo": False,
                        "posicion": "",
                        "alerta": pitch_est.pitch_counter.pitch_count >= 1,
                        "duraciones": pitch_est.pitch_counter.get_durations(),
                    },
                    "bostezo": {
                        "conteo": yawn_est.yawn_counter.yawn_count,
                        "boca_abierta": False,
                        "duraciones": yawn_est.yawn_counter.get_durations(),
                    },
                },
                "eventos": [],
            }

        er1 = features_data.get("eye_rub_first_hand") or {}
        er2 = features_data.get("eye_rub_second_hand") or {}
        fm = features_data.get("flicker_and_micro_sleep") or {}
        pitch = features_data.get("pitch") or {}
        yawn = features_data.get("yawn") or {}

        eventos = []
        if fm.get("flicker_event"):
            eventos.append({
                "tipo": "parpadeo",
                "mensaje": "Parpadeo detectado (CNN)",
                "duracion": 0,
                "conteo": fm.get("flicker_count", 0),
                "timestamp": timestamp,
            })
        if er1.get("eye_rub_event"):
            eventos.append({
                "tipo": "frotar_ojo_mano_1",
                "mensaje": "Frotar ojo (1ra mano)",
                "duracion": er1.get("eye_rub_event_duration", 0),
                "conteo": er1.get("eye_rub_count", 0),
                "timestamp": timestamp,
            })
        if er2.get("eye_rub_event"):
            eventos.append({
                "tipo": "frotar_ojo_mano_2",
                "mensaje": "Frotar ojo (2da mano)",
                "duracion": er2.get("eye_rub_event_duration", 0),
                "conteo": er2.get("eye_rub_count", 0),
                "timestamp": timestamp,
            })
        if yawn.get("yawn_event"):
            eventos.append({
                "tipo": "bostezo",
                "mensaje": "Bostezo detectado",
                "duracion": yawn.get("yawn_event_duration", 0),
                "conteo": yawn.get("yawn_count", 0),
                "timestamp": timestamp,
            })
        if fm.get("micro_sleep_event"):
            eventos.append({
                "tipo": "microsueno",
                "mensaje": "Alerta: Microsueño detectado (CNN)",
                "duracion": fm.get("micro_sleep_event_duration", 0),
                "conteo": fm.get("micro_sleep_count", 0),
                "timestamp": timestamp,
            })
        if pitch.get("pitch_event"):
            eventos.append({
                "tipo": "cabeceo",
                "mensaje": "Alerta: Cabeceo detectado",
                "duracion": pitch.get("pitch_event_duration", 0),
                "conteo": pitch.get("pitch_count", 0),
                "timestamp": timestamp,
            })

        return {
            "timestamp": timestamp,
            "rostro_detectado": True,
            "nivel_fatiga": self._calcular_nivel_fatiga(features_data, cnn),
            "cnn": cnn,
            "metricas": {
                "frotar_ojo_mano_1": {
                    "conteo": er1.get("eye_rub_count", 0),
                    "activo": bool(er1.get("eye_rub_active", False)),
                    "lado": er1.get("eye_rub_side"),
                    "duraciones": er1.get("eye_rub_durations", []),
                },
                "frotar_ojo_mano_2": {
                    "conteo": er2.get("eye_rub_count", 0),
                    "activo": bool(er2.get("eye_rub_active", False)),
                    "lado": er2.get("eye_rub_side"),
                    "duraciones": er2.get("eye_rub_durations", []),
                },
                "parpadeo": {
                    "conteo": fm.get("flicker_count", 0),
                    "ojos_cerrados": bool(fm.get("eyes_closed", False)),
                },
                "microsueno": {
                    "conteo": fm.get("micro_sleep_count", 0),
                    "alerta": fm.get("micro_sleep_count", 0) >= 1,
                    "duraciones": fm.get("micro_sleep_durations", []),
                },
                "cabeceo": {
                    "conteo": pitch.get("pitch_count", 0),
                    "cabeza_abajo": bool(pitch.get("head_down", False)),
                    "posicion": pitch.get("head_position", ""),
                    "alerta": pitch.get("pitch_count", 0) >= 1,
                    "duraciones": pitch.get("pitch_durations", []),
                },
                "bostezo": {
                    "conteo": yawn.get("yawn_count", 0),
                    "boca_abierta": bool(yawn.get("mouth_open", False)),
                    "duraciones": yawn.get("yawn_durations", []),
                },
            },
            "eventos": eventos,
        }

    def frame_processing(self, face_image: np.ndarray):
        """
        Pipeline completo frame a frame:
        1. Deteccion de 478 puntos faciales y 21 puntos de manos (MediaPipe Tasks)
        2. Recorte de ROIs de ojo derecho e izquierdo
        3. Clasificacion con modelo CNN propio (FatigueEyeCNN)
        4. Calculo de distancias y logica temporal de eventos
        5. Renderizado de visualizacion HUD y telemetria JSON/CSV
        """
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

            # Enriquecer telemetria CNN con el estado ocular fusionado (CNN + EAR + Blendshapes)
            fm_state = drowsiness_features.get("flicker_and_micro_sleep") or {}
            eyes_closed_fused = bool(fm_state.get("eyes_closed", False))
            ear_avg = float(eyes_dict.get("ear_avg", 0.30))
            ear_score = max(0.0, min(1.0, (0.265 - ear_avg) / 0.095))
            p_cnn = float(cnn_result.get("prob_cerrado_promedio", 0.0))
            prob_combinada = max(p_cnn, ear_score) if eyes_closed_fused else min(p_cnn, max(ear_score, p_cnn * 0.6))
            cnn_result["ambos_ojos_cerrados_fusion"] = eyes_closed_fused
            cnn_result["prob_cierre_combinada"] = round(prob_combinada, 4)
            cnn_result["ear_avg"] = round(ear_avg, 3)
            cnn_result["roll_deg"] = round(roll_deg, 1)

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

    def analyze_static_image(self, image_bgr: np.ndarray) -> dict[str, Any]:
        """
        Analiza una imagen estatica (ya sea un rostro completo de conductor
        o un recorte ocular individual del dataset de pruebas MRL Eye).
        """
        key_points, face_found, sketch = self.points_extractor.process(image_bgr)
        annotated = image_bgr.copy()

        if face_found:
            eyes_dict = key_points.get("eyes", {})
            roi_der, box_der = extraer_roi_ojo_desde_landmarks(
                image_bgr, eyes_dict.get("right_contour", [])
            )
            roi_izq, box_izq = extraer_roi_ojo_desde_landmarks(
                image_bgr, eyes_dict.get("left_contour", [])
            )
            cnn_res = self.cnn_classifier.classify_eyes(roi_der, roi_izq)
            annotated = self.visualizer.draw_eye_boxes(annotated, box_der, box_izq, cnn_res)

            p_cerr = cnn_res["prob_cerrado_promedio"]
            p_abie = cnn_res["prob_abierto_promedio"]
            etiqueta = "Ojos Cerrados (Fatiga)" if cnn_res["ambos_ojos_cerrados"] else "Ojos Abiertos (Alerta)"
            conf_clase = p_cerr if cnn_res["ambos_ojos_cerrados"] else p_abie
            return {
                "modo": "rostro_completo_mediapipe_cnn",
                "rostro_detectado": True,
                "clase_predicha": cnn_res["etiqueta"],
                "etiqueta_legible": etiqueta,
                "prob_cerrado": p_cerr,
                "prob_abierto": p_abie,
                "prob_cerrado_der": cnn_res["prob_cerrado_der"],
                "prob_cerrado_izq": cnn_res["prob_cerrado_izq"],
                "confianza_pct": round(conf_clase * 100.0, 2),
                "latencia_ms": cnn_res["latencia_ms"],
                "annotated_image": annotated,
                "sketch_image": sketch,
            }

        # Si no hay rostro completo (p. ej. recorte ocular del dataset de pruebas), clasificar directamente con la CNN
        single_res = self.cnn_classifier.classify_single_eye(image_bgr)
        vis = cv2.resize(annotated, (256, 256), interpolation=cv2.INTER_CUBIC)
        color = (40, 50, 255) if single_res["clase_predicha"] == "ojos_cerrados" else (60, 230, 90)
        cv2.rectangle(vis, (4, 4), (251, 251), color, 4)
        self.visualizer.draw_report_text(
            vis,
            f"{single_res['clase_predicha'].upper()} ({single_res['confianza_pct']:.1f}%)",
            (10, 240),
            color,
            scale=0.52,
        )
        return {
            "modo": "roi_ocular_directo_cnn",
            "rostro_detectado": False,
            "clase_predicha": single_res["clase_predicha"],
            "etiqueta_legible": single_res["etiqueta_legible"],
            "prob_cerrado": single_res["prob_cerrado"],
            "prob_abierto": single_res["prob_abierto"],
            "confianza_pct": single_res["confianza_pct"],
            "latencia_ms": single_res["latencia_ms"],
            "annotated_image": vis,
            "sketch_image": vis,
        }
