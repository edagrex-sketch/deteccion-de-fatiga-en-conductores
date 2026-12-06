"""
visualization/main.py
Renderiza el HUD en espanol sobre el sketch de malla facial y sobre el frame
de camara, incluyendo las cajas ROI de ojos, probabilidades en vivo de la CNN
FatigueEyeCNN y el estado de fatiga del conductor.
"""

from typing import Optional, Tuple

import cv2
import numpy as np


class ReportVisualizer:
    def __init__(self):
        self.warnings = {
            "eye_rub_first_hand": 10,
            "eye_rub_second_hand": 10,
            "micro_sleep": 1,
            "pitch": 1,
            "flicker": 20,
            "yawn": 10,
        }
        self.feature_labels = {
            "eye_rub_first_hand": "Frotar ojo (1ra mano)",
            "eye_rub_second_hand": "Frotar ojo (2da mano)",
            "flicker": "Parpadeos (CNN)",
            "micro_sleep": "Microsuenos (CNN)",
            "pitch": "Cabeceo",
            "yawn": "Bostezo",
        }

    def get_color(self, report_status: str) -> Tuple[int, int, int]:
        if report_status == "waiting":
            return (180, 180, 180)
        if report_status == "warning":
            return (0, 220, 255)
        if report_status == "alarm":
            return (60, 60, 255)
        return (80, 235, 110)

    def draw_report_text(
        self,
        canvas: np.ndarray,
        text: str,
        position: Tuple[int, int],
        color: Tuple[int, int, int],
        scale: float = 0.55,
        thickness: int = 1,
    ):
        cv2.putText(canvas, text, position, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    def draw_eye_boxes(
        self,
        canvas: np.ndarray,
        right_box: Optional[Tuple[int, int, int, int]],
        left_box: Optional[Tuple[int, int, int, int]],
        cnn_data: dict,
    ) -> np.ndarray:
        if not cnn_data or not cnn_data.get("disponible"):
            return canvas

        if right_box is not None:
            x1, y1, x2, y2 = right_box
            fused_closed = bool(cnn_data.get("ambos_ojos_cerrados_fusion", False))
            closed = fused_closed or cnn_data.get("ojo_der_cerrado", False)
            prob = max(cnn_data.get("prob_cerrado_der", 0.0), cnn_data.get("prob_cierre_combinada", 0.0) if fused_closed else 0.0) * 100.0
            color = (40, 50, 255) if closed else (60, 230, 90)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"DER: {'CERR' if closed else 'ABI'} {prob:.0f}%"
            self.draw_report_text(canvas, label, (x1, max(16, y1 - 6)), color, scale=0.45)

        if left_box is not None:
            x1, y1, x2, y2 = left_box
            fused_closed = bool(cnn_data.get("ambos_ojos_cerrados_fusion", False))
            closed = fused_closed or cnn_data.get("ojo_izq_cerrado", False)
            prob = max(cnn_data.get("prob_cerrado_izq", 0.0), cnn_data.get("prob_cierre_combinada", 0.0) if fused_closed else 0.0) * 100.0
            color = (40, 50, 255) if closed else (60, 230, 90)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            label = f"IZQ: {'CERR' if closed else 'ABI'} {prob:.0f}%"
            self.draw_report_text(canvas, label, (x1, max(16, y1 - 6)), color, scale=0.45)

        return canvas

    def visualize_all_reports(
        self,
        sketch: np.ndarray,
        report_data: dict,
        right_box: Optional[Tuple[int, int, int, int]] = None,
        left_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> np.ndarray:
        er1 = report_data.get("eye_rub_first_hand") or {}
        er2 = report_data.get("eye_rub_second_hand") or {}
        fm = report_data.get("flicker_and_micro_sleep") or {}
        pitch = report_data.get("pitch") or {}
        yawn = report_data.get("yawn") or {}
        cnn = report_data.get("cnn") or {}

        # Panel semitransparente para mejorar legibilidad del HUD
        overlay = sketch.copy()
        cv2.rectangle(overlay, (6, 6), (340, 245), (15, 23, 42), -1)
        cv2.addWeighted(overlay, 0.58, sketch, 0.42, 0, sketch)

        # Cabecera CNN + estado ocular fusionado
        if cnn.get("disponible"):
            eyes_closed_now = bool(fm.get("eyes_closed", cnn.get("ambos_ojos_cerrados", False)))
            p_cerr = cnn.get("prob_cierre_combinada", cnn.get("prob_cerrado_promedio", 0.0)) * 100.0
            estado_cnn = "OJOS CERRADOS" if eyes_closed_now else "OJOS ABIERTOS"
            c_cnn = self.get_color("alarm" if eyes_closed_now else "normal")
            self.draw_report_text(sketch, f"CNN: {estado_cnn} ({p_cerr:.1f}%)", (14, 28), c_cnn, scale=0.58)
        else:
            self.draw_report_text(sketch, "CNN: Esperando rostro...", (14, 28), self.get_color("waiting"), scale=0.55)

        lines = [
            (
                f"Parpadeos (CNN): {fm.get('flicker_count', 0)}" + (" [CERRADOS]" if fm.get("eyes_closed") else ""),
                "warning" if fm.get("eyes_closed") else "normal",
            ),
            (
                f"Microsuenos (CNN): {fm.get('micro_sleep_count', 0)}" + (" [ALERTA!]" if fm.get("micro_sleep_count", 0) >= 1 else ""),
                "alarm" if fm.get("micro_sleep_count", 0) >= 1 else "normal",
            ),
            (
                f"Bostezos: {yawn.get('yawn_count', 0)}" + (" [BOCA ABIERTA]" if yawn.get("mouth_open") else ""),
                "warning" if yawn.get("mouth_open") else "normal",
            ),
            (
                f"Cabeceos: {pitch.get('pitch_count', 0)}" + (" [CABEZA ABAJO]" if pitch.get("head_down") else ""),
                "alarm" if pitch.get("pitch_count", 0) >= 1 else ("warning" if pitch.get("head_down") else "normal"),
            ),
            (
                f"Frotar ojo (1ra mano): {er1.get('eye_rub_count', 0)}" + (" [ACTIVO]" if er1.get("eye_rub_active") else ""),
                "warning" if er1.get("eye_rub_active") else "normal",
            ),
            (
                f"Frotar ojo (2da mano): {er2.get('eye_rub_count', 0)}" + (" [ACTIVO]" if er2.get("eye_rub_active") else ""),
                "warning" if er2.get("eye_rub_active") else "normal",
            ),
        ]

        y_pos = 62
        for text, level in lines:
            self.draw_report_text(sketch, text, (14, y_pos), self.get_color(level), scale=0.52)
            y_pos += 30

        self.draw_eye_boxes(sketch, right_box, left_box, cnn)

        # Banner inferior de alerta si hay microsueño o cabeceo prolongado activo (>= 1.0 s)
        if (
            (fm.get("eyes_closed") and fm.get("closed_duration_current", 0.0) >= 1.0)
            or (pitch.get("head_down") and pitch.get("head_down_duration_current", 0.0) >= 1.0)
        ):
            h, w = sketch.shape[:2]
            cv2.rectangle(sketch, (0, h - 46), (w, h), (30, 30, 220), -1)
            self.draw_report_text(
                sketch,
                "ALERTA CRITICA DE FATIGA: MICROSUENO / CABECEO - LEVANTATE!",
                (14, h - 16),
                (255, 255, 255),
                scale=0.52,
                thickness=2,
            )

        return sketch
