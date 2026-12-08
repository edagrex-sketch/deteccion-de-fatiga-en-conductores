"""
04_generar_diagramas.py
Genera diagramas visuales de alta resolucion para el README.md y la presentacion:
    1. graficas/diagrama_arquitectura_cnn.png (Diagrama de capas de FatigueEyeCNN)
    2. graficas/diagrama_flujo_aplicacion.png (Flujo desde captura hasta visualizacion)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def dibujar_caja(ax, x, y, w, h, titulo, subtitulo, color_borde, color_fondo, titulo_color="#0f172a"):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        linewidth=2.0,
        edgecolor=color_borde,
        facecolor=color_fondo,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.70,
        titulo,
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=titulo_color,
    )
    ax.text(
        x + w / 2,
        y + h * 0.31,
        subtitulo,
        ha="center",
        va="center",
        fontsize=8.0,
        color="#334155",
        linespacing=1.32,
    )


def dibujar_flecha(ax, x1, y1, x2, y2, color="#475569"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.45", "color": color, "lw": 2.0},
    )


def generar_diagrama_arquitectura(out_dir: Path, params: int = 207546) -> None:
    """Dibuja el diagrama completo de capas de la CNN FatigueEyeCNN."""
    fig, ax = plt.subplots(figsize=(15.5, 6.2), dpi=220)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 6.4)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(
        8.0,
        5.95,
        "Arquitectura de la Red Neuronal Convolucional — FatigueEyeCNN",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        8.0,
        5.50,
        f"Clasificación binaria de estado ocular (Ojos Cerrados vs. Ojos Abiertos) · Entrada 48×48×1 (CLAHE) · {params:,} parámetros",
        ha="center",
        va="center",
        fontsize=10.0,
        color="#475569",
    )

    bloques = [
        ("Entrada", "Imagen ROI Ocular\n48 × 48 × 1\nEscala de Grises\n+ CLAHE [0, 1]", "#0284c7", "#e0f2fe"),
        ("Bloque Conv 1", "Conv2D (24, 3×3)\nBatchNorm + ReLU\nMaxPool (2×2)\nDropout (0.15)\n→ 24 × 24 × 24", "#2563eb", "#dbeafe"),
        ("Bloque Conv 2", "Conv2D (48, 3×3)\nBatchNorm + ReLU\nMaxPool (2×2)\nDropout (0.20)\n→ 12 × 12 × 48", "#4f46e5", "#e0e7ff"),
        ("Bloque Conv 3", "Conv2D (96, 3×3)\nBatchNorm + ReLU\nMaxPool (2×2)\nDropout (0.25)\n→ 6 × 6 × 96", "#7c3aed", "#ede9fe"),
        ("Bloque Conv 4", "Conv2D (160, 3×3)\nBatchNorm + ReLU\nGlobalAvgPool2D\n→ Vector (160)", "#9333ea", "#f3e8ff"),
        ("Cabezal Denso", "Dense (96)\nBatchNorm + ReLU\nDropout (0.35)\n→ Vector (96)", "#d97706", "#fef3c7"),
        ("Salida Softmax", "Dense (2, Softmax)\n[0] Ojos Cerrados\n[1] Ojos Abiertos\nProbabilidades ∈ [0,1]", "#dc2626", "#fee2e2"),
    ]

    w = 1.92
    h = 3.25
    gap = 0.30
    start_x = 0.38
    y = 1.65

    for idx, (tit, sub, cb, cf) in enumerate(bloques):
        x = start_x + idx * (w + gap)
        dibujar_caja(ax, x, y, w, h, tit, sub, cb, cf)
        if idx < len(bloques) - 1:
            dibujar_flecha(ax, x + w + 0.03, y + h / 2, x + w + gap - 0.03, y + h / 2)

    resumen = FancyBboxPatch(
        (0.38, 0.35),
        15.24,
        0.85,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.3,
        edgecolor="#cbd5e1",
        facecolor="#f8fafc",
    )
    ax.add_patch(resumen)
    ax.text(
        8.0,
        0.78,
        "Dataset: 84,898 imágenes reales (37 sujetos)   |   Optimizador: Adam (lr=1.2e-3)   |   Pérdida: SparseCategoricalCrossentropy   |   Exportación: 2.46 MB (.keras / .h5)",
        ha="center",
        va="center",
        fontsize=8.9,
        fontweight="bold",
        color="#1e293b",
    )

    fig.tight_layout()
    fig.savefig(out_dir / "diagrama_arquitectura_cnn.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def generar_diagrama_flujo_aplicacion(out_dir: Path, latency_ms: float = 14.0) -> None:
    """Dibuja el pipeline completo desde captura de imagen hasta visualizacion y alerta."""
    fig, ax = plt.subplots(figsize=(15.5, 7.0), dpi=220)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(
        8.0,
        6.75,
        "Flujo de Funcionamiento de la Aplicación (Captura → CNN → Visualización y Alerta)",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        8.0,
        6.30,
        "Integración híbrida de MediaPipe FaceLandmarker/HandLandmarker + Modelo CNN FatigueEyeCNN + Motor Temporal",
        ha="center",
        va="center",
        fontsize=10.0,
        color="#475569",
    )

    fila1 = [
        ("1. Captura de Imagen", "Cámara Web / Video\no Imagen local\n(OpenCV MSMF/DSHOW)\nFrame BGR 640×480", "#0284c7", "#e0f2fe"),
        ("2. Detección Facial", "MediaPipe Tasks 1.2\n478 puntos faciales\n+ 21 puntos manos\n(Contornos oculares)", "#2563eb", "#dbeafe"),
        ("3. Extracción de ROI", "Recorte Ojo Izquierdo\ny Ojo Derecho\nGrises + CLAHE\nResize 48×48×1 [0,1]", "#4f46e5", "#e0e7ff"),
        ("4. Inferencia CNN", f"modelo_fatiga_cnn.keras\nBatch de 2 ojos\nP(Cerrado), P(Abierto)\n~{latency_ms:.1f} ms/frame (CPU)", "#7c3aed", "#ede9fe"),
    ]

    w, h, gap = 3.4, 2.0, 0.50
    x0 = 0.45
    y_top = 3.75
    for idx, (tit, sub, cb, cf) in enumerate(fila1):
        x = x0 + idx * (w + gap)
        dibujar_caja(ax, x, y_top, w, h, tit, sub, cb, cf)
        if idx < len(fila1) - 1:
            dibujar_flecha(ax, x + w + 0.05, y_top + h / 2, x + w + gap - 0.05, y_top + h / 2)

    x4_center = x0 + 3 * (w + gap) + w / 2
    dibujar_flecha(ax, x4_center, y_top - 0.06, x4_center, 2.98)

    fila2 = [
        ("7. Interfaz y Reportes", "App Escritorio (PySide6)\nSelector de cámara\nAnálisis de imagen local\nReportes CSV / JSON", "#059669", "#d1fae5"),
        ("6. Visualización HUD", "Malla facial + cajas ROI\nBarra P(Cerrado) CNN\nNivel de fatiga en vivo\nEstado de cada evento", "#0d9488", "#ccfbf1"),
        ("5. Motor Temporal y Alerta", "Parpadeo (CNN)\nMicrosueño ≥1.0s → Alerta\nVoz cálida neuronal (WAV)\nBostezo · Cabeceo · Manos", "#dc2626", "#fee2e2"),
    ]

    w2, h2, gap2 = 4.65, 2.15, 0.57
    x0_bot = 0.45
    y_bot = 0.72
    for idx, (tit, sub, cb, cf) in enumerate(fila2):
        x = x0_bot + idx * (w2 + gap2)
        dibujar_caja(ax, x, y_bot, w2, h2, tit, sub, cb, cf)

    x5_left = x0_bot + 2 * (w2 + gap2)
    x6_right = x0_bot + 1 * (w2 + gap2) + w2
    x6_left = x0_bot + 1 * (w2 + gap2)
    x7_right = x0_bot + w2
    dibujar_flecha(ax, x5_left - 0.05, y_bot + h2 / 2, x6_right + 0.05, y_bot + h2 / 2)
    dibujar_flecha(ax, x6_left - 0.05, y_bot + h2 / 2, x7_right + 0.05, y_bot + h2 / 2)

    fig.tight_layout()
    fig.savefig(out_dir / "diagrama_flujo_aplicacion.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    base_dir = Path(__file__).resolve().parent
    out_dir = base_dir / "graficas"
    out_dir.mkdir(parents=True, exist_ok=True)
    params = 207546
    lat = 14.0
    ts = base_dir / "resultados" / "training_summary.json"
    tm = base_dir / "resultados" / "test_metrics.json"
    if ts.exists():
        params = json.loads(ts.read_text(encoding="utf-8")).get("parametros_totales", params)
    if tm.exists():
        lat = json.loads(tm.read_text(encoding="utf-8")).get("latencia_inferencia_ms_por_frame_2_ojos", lat)
    generar_diagrama_arquitectura(out_dir, params=params)
    generar_diagrama_flujo_aplicacion(out_dir, latency_ms=lat)
    print(f"[OK] Diagramas generados en: {out_dir}")


if __name__ == "__main__":
    main()
