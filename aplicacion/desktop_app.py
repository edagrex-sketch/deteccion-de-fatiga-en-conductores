"""
aplicacion/desktop_app.py
Aplicacion de escritorio nativa (PySide6 + OpenCV + TensorFlow/Keras CNN)
para la deteccion de fatiga en conductores en tiempo real, compatible con
Python 3.13 en Windows sin requerir servidores externos obligatorios.

Permite:
- Seleccionar camara (0 Laptop, 1 Externa, 2 Camo Studio)
- Ejecutar inferencia en tiempo real con el modelo CNN exportado (FatigueEyeCNN)
- Visualizar simultaneamente video anotado con cajas ROI + malla facial HUD
- Disparar alerta sonora en espanol ("¡Levantate!") al detectar microsueño o cabeceo >= 1.0s
- Evaluar imagenes estaticas locales (rostros o recortes oculares) desde disco y probar la alerta de voz
"""

import os

# Silenciar avisos informativos de TensorFlow, oneDNN, absl y MediaPipe en consola
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")

import logging
import subprocess
import sys
import threading
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)


@contextmanager
def _silenciar_stderr_nativo():
    """Oculta mensajes informativos C++ de MediaPipe/LiteRT durante la carga."""
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        saved_fd = os.dup(2)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
    except OSError:
        saved_fd = None
    try:
        yield
    finally:
        if saved_fd is not None:
            os.dup2(saved_fd, 2)
            os.close(saved_fd)

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

try:
    import sounddevice as sd
except ImportError:
    sd = None

try:
    import winsound
except ImportError:
    winsound = None

import wave

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from drowsiness_processor.main import DrowsinessDetectionSystem


class DesktopVoiceAlert:
    def __init__(self, cooldown: float = 2.0):
        self.cooldown = cooldown
        self._last = 0.0
        self.wav_path = str(APP_DIR / "alerts" / "levantate.wav")
        self._audio_data: Optional[np.ndarray] = None
        self._sample_rate: int = 44100
        self._load_wav()

    def _load_wav(self):
        if not os.path.exists(self.wav_path):
            return
        try:
            with wave.open(self.wav_path, "rb") as wf:
                self._sample_rate = wf.getframerate()
                ch = wf.getnchannels()
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
                arr = raw.astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch)
                self._audio_data = arr
        except Exception:
            self._audio_data = None

    def trigger(self, force: bool = False):
        now = time.monotonic()
        if not force and (now - self._last < self.cooldown):
            return
        self._last = now

        if sd is not None and self._audio_data is not None:
            try:
                sd.stop()
                sd.play(self._audio_data, self._sample_rate)
                return
            except Exception:
                pass

        if winsound is not None and os.path.exists(self.wav_path):
            try:
                winsound.PlaySound(self.wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
                return
            except Exception:
                pass

        threading.Thread(
            target=lambda: subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak('¡Levántate!')",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ),
            daemon=True,
        ).start()


def bgr_to_pixmap(img_bgr: np.ndarray, max_w: int = 580, max_h: int = 420) -> QPixmap:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg).scaled(max_w, max_h, Qt.KeepAspectRatio, Qt.SmoothTransformation)


class FatigueDesktopWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DriveGuard CNN — Aplicación de Escritorio (Detección de Fatiga)")
        self.resize(1240, 740)
        self.setStyleSheet(
            """
            QMainWindow { background-color: #f8fafc; color: #0f172a; }
            QLabel { color: #0f172a; font-size: 13px; }
            QPushButton {
                background-color: #2563eb; color: #ffffff; border: none;
                border-radius: 8px; padding: 9px 16px; font-weight: bold; font-size: 13px;
            }
            QPushButton:hover { background-color: #1d4ed8; }
            QPushButton:disabled { background-color: #cbd5e1; color: #64748b; }
            QComboBox {
                background-color: #ffffff; color: #0f172a; border: 1px solid #cbd5e1;
                border-radius: 6px; padding: 6px 10px;
            }
            QComboBox QAbstractItemView {
                background-color: #ffffff; color: #0f172a; selection-background-color: #dbeafe;
            }
            QProgressBar {
                background-color: #e2e8f0; border: 1px solid #cbd5e1;
                border-radius: 6px; text-align: center; color: #0f172a; font-weight: bold; height: 22px;
            }
            QProgressBar::chunk { background-color: #ef4444; border-radius: 5px; }
            """
        )

        with _silenciar_stderr_nativo():
            self.detector = DrowsinessDetectionSystem()
        self.voice_alert = DesktopVoiceAlert()
        self.cap: Optional[cv2.VideoCapture] = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._process_next_frame)

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(14)
        root.setContentsMargins(18, 16, 18, 16)

        header = QLabel("DriveGuard CNN — Monitor de Fatiga en Conductores (FatigueEyeCNN + MediaPipe Tasks)")
        header.setStyleSheet("font-size: 18px; font-weight: bold; color: #1d4ed8;")
        root.addWidget(header)

        controls = QHBoxLayout()
        self.cam_combo = QComboBox()
        self._refresh_cameras(initial=True)

        self.btn_start = QPushButton("Iniciar Cámara + CNN")
        self.btn_start.clicked.connect(self.start_camera)

        self.btn_stop = QPushButton("Detener")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #dc2626;")
        self.btn_stop.clicked.connect(self.stop_camera)

        self.btn_analyze_img = QPushButton("Analizar Imagen (CNN)")
        self.btn_analyze_img.setStyleSheet("background-color: #0d9488;")
        self.btn_analyze_img.clicked.connect(self.analyze_image_dialog)

        self.btn_test_voice = QPushButton("Probar Voz")
        self.btn_test_voice.setStyleSheet("background-color: #475569;")
        self.btn_test_voice.clicked.connect(lambda: self.voice_alert.trigger(force=True))

        controls.addWidget(self.cam_combo)
        controls.addWidget(self.btn_start)
        controls.addWidget(self.btn_stop)
        controls.addWidget(self.btn_analyze_img)
        controls.addWidget(self.btn_test_voice)
        controls.addStretch()
        root.addLayout(controls)

        self.status_banner = QLabel("Estado: Listo — Modelo CNN cargado (modelo_fatiga_cnn.keras)")
        self.status_banner.setStyleSheet(
            "background-color: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 14px; font-weight: bold;"
        )
        root.addWidget(self.status_banner)

        videos = QHBoxLayout()
        self.lbl_cam = QLabel("Vista Cámara + Cajas ROI CNN")
        self.lbl_cam.setAlignment(Qt.AlignCenter)
        self.lbl_cam.setMinimumSize(560, 400)
        self.lbl_cam.setStyleSheet("background-color: #ffffff; color: #64748b; border: 1px solid #cbd5e1; border-radius: 10px; font-weight: bold;")

        self.lbl_sketch = QLabel("Malla Facial (478 pts) + HUD")
        self.lbl_sketch.setAlignment(Qt.AlignCenter)
        self.lbl_sketch.setMinimumSize(560, 400)
        self.lbl_sketch.setStyleSheet("background-color: #ffffff; color: #64748b; border: 1px solid #cbd5e1; border-radius: 10px; font-weight: bold;")

        videos.addWidget(self.lbl_cam)
        videos.addWidget(self.lbl_sketch)
        root.addLayout(videos)

        bar_row = QHBoxLayout()
        bar_row.addWidget(QLabel("Probabilidad CNN Ojos Cerrados:"))
        self.prob_bar = QProgressBar()
        self.prob_bar.setRange(0, 100)
        self.prob_bar.setValue(0)
        bar_row.addWidget(self.prob_bar)
        self.lbl_metrics = QLabel("Parpadeos: 0 | Microsueños: 0 | Bostezos: 0 | Cabeceos: 0 | Latencia: 0 ms")
        self.lbl_metrics.setStyleSheet("color: #334155; font-weight: bold;")
        bar_row.addWidget(self.lbl_metrics)
        root.addLayout(bar_row)

    def _open_camera(self, cam_idx: int) -> Optional[cv2.VideoCapture]:
        for backend in (cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY):
            cap = cv2.VideoCapture(cam_idx, backend)
            if cap.isOpened():
                for _ in range(5):
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        return cap
                    time.sleep(0.02)
            cap.release()
        return None

    def _refresh_cameras(self, initial: bool = False):
        self.cam_combo.clear()
        found_hd_idx = None
        for idx in range(5):
            cap = self._open_camera(idx)
            if cap is not None:
                ret, frame = cap.read()
                res_txt = ""
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    res_txt = f" ({w}×{h})"
                    if w >= 1280 and found_hd_idx is None:
                        found_hd_idx = self.cam_combo.count()
                cap.release()
                tag = " — HD / Camo" if "1280" in res_txt or "1920" in res_txt else ""
                self.cam_combo.addItem(f"Cámara {idx}{res_txt}{tag}", idx)

        if self.cam_combo.count() == 0:
            self.cam_combo.addItem("Cámara 0 (predeterminada)", 0)
            self.cam_combo.addItem("Cámara 1", 1)
            self.cam_combo.addItem("Cámara 2", 2)
        elif found_hd_idx is not None:
            self.cam_combo.setCurrentIndex(found_hd_idx)

        if not initial and hasattr(self, "status_banner"):
            self.status_banner.setText(f"Estado: {self.cam_combo.count()} cámara(s) detectada(s) y listas.")

    def start_camera(self):
        cam_idx = int(self.cam_combo.currentData())
        cap = self._open_camera(cam_idx)
        if cap is None:
            QMessageBox.warning(self, "Cámara no disponible", f"No se pudo abrir la cámara {cam_idx}.")
            return
        self.cap = cap
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.timer.start(33)

    def stop_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.status_banner.setText("Estado: Detenido")

    def _process_next_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return
        h, w = frame.shape[:2]
        if w > 640:
            frame = cv2.resize(frame, (640, int(h * 640.0 / w)))

        _, sketch, _ = self.detector.frame_processing(frame)
        annotated = self.detector.last_annotated
        tel = self.detector.last_telemetry

        self.lbl_cam.setPixmap(bgr_to_pixmap(annotated))
        self.lbl_sketch.setPixmap(bgr_to_pixmap(sketch))

        cnn = tel.get("cnn", {})
        prob_val = cnn.get("prob_cierre_combinada", cnn.get("prob_cerrado_promedio", 0.0))
        prob_pct = int(round(prob_val * 100))
        self.prob_bar.setValue(prob_pct)

        m = tel.get("metricas", {})
        self.lbl_metrics.setText(
            f"Parpadeos: {m.get('parpadeo', {}).get('conteo', 0)} | "
            f"Microsueños: {m.get('microsueno', {}).get('conteo', 0)} | "
            f"Bostezos: {m.get('bostezo', {}).get('conteo', 0)} | "
            f"Cabeceos: {m.get('cabeceo', {}).get('conteo', 0)} | "
            f"Latencia CNN: {cnn.get('latencia_ms', 0.0):.1f} ms"
        )

        nivel = tel.get("nivel_fatiga", "sin_rostro")
        if nivel == "alerta_critica":
            self.status_banner.setText("ALERTA CRÍTICA: MICROSUEÑO / CABECEO DETECTADO — ¡LEVÁNTATE!")
            self.status_banner.setStyleSheet("background-color: #fee2e2; color: #991b1b; border: 2px solid #ef4444; border-radius: 8px; padding: 10px 14px; font-weight: bold;")
            self.voice_alert.trigger()
        elif nivel == "fatiga_alta":
            self.status_banner.setText("FATIGA ALTA: Se registraron episodios previos de microsueño o cabeceo — manténgase atento")
            self.status_banner.setStyleSheet("background-color: #ffedd5; color: #9a3412; border: 2px solid #f97316; border-radius: 8px; padding: 10px 14px; font-weight: bold;")
        elif nivel == "alerta_normal":
            self.status_banner.setText("Estado: CONDUCTOR ALERTA (Ojos Abiertos verificados por CNN)")
            self.status_banner.setStyleSheet("background-color: #dcfce7; color: #166534; border: 1px solid #22c55e; border-radius: 8px; padding: 10px 14px; font-weight: bold;")
        elif nivel == "precaucion":
            self.status_banner.setText("Estado: PRECAUCIÓN (Ojos cerrados / bostezo / cabeceo detectado)")
            self.status_banner.setStyleSheet("background-color: #fef3c7; color: #92400e; border: 1px solid #f59e0b; border-radius: 8px; padding: 10px 14px; font-weight: bold;")
        else:
            self.status_banner.setText("Estado: Sin rostro detectado en cámara")
            self.status_banner.setStyleSheet("background-color: #ffffff; color: #475569; border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 14px; font-weight: bold;")

    def analyze_image_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Seleccionar imagen de conductor o recorte ocular",
            str(APP_DIR.parent),
            "Imágenes (*.png *.jpg *.jpeg *.webp)",
        )
        if not path:
            return
        try:
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is None:
            QMessageBox.warning(self, "Error", "No se pudo leer la imagen seleccionada.")
            return
        if self.cap is not None:
            self.stop_camera()
        res = self.detector.analyze_static_image(img)
        self.lbl_cam.setPixmap(bgr_to_pixmap(res["annotated_image"]))
        self.lbl_sketch.setPixmap(bgr_to_pixmap(res["sketch_image"]))
        self.prob_bar.setValue(int(round(res["prob_cerrado"] * 100)))
        self.status_banner.setText(
            f"Predicción CNN: {res['etiqueta_legible']} | Confianza: {res['confianza_pct']}% | Latencia: {res['latencia_ms']} ms"
        )

    def closeEvent(self, event):
        self.stop_camera()
        for landmarker in (
            getattr(self.detector.points_extractor.face_mesh.inference, "landmarker", None),
            getattr(self.detector.points_extractor.hands.inference, "landmarker", None),
        ):
            if landmarker is not None:
                try:
                    landmarker.close()
                except Exception:
                    pass
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = FatigueDesktopWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
