"""
03_evaluar_cnn.py
Evalua el modelo CNN exportado (modelo_fatiga_cnn.keras) sobre el conjunto
de pruebas inedito (imagenes y sujetos nunca vistos durante entrenamiento ni
validacion), calcula metricas detalladas y genera todas las graficas exigidas:
    - epocas_vs_error.png (relacion epocas - magnitud de error)
    - epocas_vs_precision.png
    - curvas_entrenamiento_completas.png
    - matriz_confusion_pruebas.png
    - curva_roc_pruebas.png
    - ejemplos_predicciones_test.png
"""

import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from tensorflow import keras

IMG_SIZE = 48
CLASS_NAMES = ["ojos_cerrados", "ojos_abiertos"]
CLASS_LABELS_ES = ["Ojos Cerrados\n(Fatiga)", "Ojos Abiertos\n(Alerta)"]
CLASS_LABELS_SHORT = ["Ojos Cerrados", "Ojos Abiertos"]


def configurar_estilo_graficas() -> None:
    """Establece una paleta limpia y legible de alta resolucion para reportes."""
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.8,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    })


def preprocesar_imagen_ocular(img_gray: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """Aplica el mismo preprocesamiento CLAHE + resize + normalizacion que en entrenamiento."""
    if img_gray.ndim == 3:
        img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    img_eq = clahe.apply(img_gray)
    img_resized = cv2.resize(img_eq, (img_size, img_size), interpolation=cv2.INTER_AREA)
    img_norm = img_resized.astype(np.float32) / 255.0
    return np.expand_dims(img_norm, axis=-1)


def _cargar_uno_test(args: tuple[str, int]):
    path_str, class_idx = args
    img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return preprocesar_imagen_ocular(img, IMG_SIZE), class_idx, img, path_str


def cargar_conjunto_pruebas(test_dir: Path) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[str]]:
    """Carga en paralelo todas las imagenes del conjunto de prueba inedito."""
    from concurrent.futures import ThreadPoolExecutor

    tareas = []
    for class_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = test_dir / cls_name
        for path in sorted(cls_dir.glob("*.png")):
            tareas.append((str(path), class_idx))

    X_list, y_list, raw_imgs, paths = [], [], [], []
    with ThreadPoolExecutor(max_workers=min(12, (os.cpu_count() or 4) + 2)) as ex:
        for res in ex.map(_cargar_uno_test, tareas, chunksize=64):
            if res is None:
                continue
            x_arr, lbl, raw, p = res
            X_list.append(x_arr)
            y_list.append(lbl)
            raw_imgs.append(raw)
            paths.append(p)
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32), raw_imgs, paths


def graficar_epocas_vs_error(df_hist: pd.DataFrame, out_dir: Path) -> None:
    """Genera la grafica principal: Relacion Epocas vs. Magnitud de Error (Loss)."""
    epochs = df_hist["epoch"].to_numpy() + 1
    train_loss = df_hist["loss"].to_numpy()
    val_loss = df_hist["val_loss"].to_numpy()
    best_idx = int(np.argmin(val_loss))
    best_ep = int(epochs[best_idx])
    best_vl = float(val_loss[best_idx])

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    ax.plot(epochs, train_loss, color="#2563eb", linewidth=2.4, marker="o", markersize=4.5, label="Error de Entrenamiento (Train Loss)")
    ax.plot(epochs, val_loss, color="#dc2626", linewidth=2.4, marker="s", markersize=4.5, label="Error de Validación (Val Loss)")
    ax.axvline(best_ep, color="#059669", linestyle=":", linewidth=1.8, alpha=0.9)
    ax.scatter([best_ep], [best_vl], color="#059669", s=95, zorder=5, label=f"Mejor Época ({best_ep}) — Val Loss: {best_vl:.4f}")

    ax.annotate(
        f"Mínimo Val Loss\nÉpoca {best_ep}: {best_vl:.4f}",
        xy=(best_ep, best_vl),
        xytext=(max(2.5, best_ep - 5.5), max(val_loss) * 0.78),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.8},
        fontsize=9.5,
        fontweight="bold",
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#ecfdf5", "edgecolor": "#10b981"},
    )

    ax.set_title("Relación Épocas vs. Magnitud de Error (Función de Pérdida - FatigueEyeCNN)")
    ax.set_xlabel("Épocas de Entrenamiento")
    ax.set_ylabel("Magnitud de Error (Sparse Categorical Cross-Entropy)")
    ax.set_xlim(0.5, len(epochs) + 0.5)
    ax.set_ylim(bottom=-0.04)
    ax.legend(loc="upper right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_dir / "epocas_vs_error.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_epocas_vs_precision(df_hist: pd.DataFrame, out_dir: Path) -> None:
    """Genera la grafica de Precision (Accuracy) por epoca."""
    epochs = df_hist["epoch"].to_numpy() + 1
    train_acc = df_hist["accuracy"].to_numpy() * 100.0
    val_acc = df_hist["val_accuracy"].to_numpy() * 100.0
    best_idx = int(np.argmin(df_hist["val_loss"].to_numpy()))
    best_ep = int(epochs[best_idx])
    best_va = float(val_acc[best_idx])

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=200)
    ax.plot(epochs, train_acc, color="#2563eb", linewidth=2.4, marker="o", markersize=4.5, label="Precisión de Entrenamiento (%)")
    ax.plot(epochs, val_acc, color="#16a34a", linewidth=2.4, marker="s", markersize=4.5, label="Precisión de Validación (%)")
    ax.axvline(best_ep, color="#0f766e", linestyle=":", linewidth=1.8, alpha=0.9)
    ax.scatter([best_ep], [best_va], color="#0f766e", s=95, zorder=5, label=f"Mejor Época ({best_ep}) — Val Acc: {best_va:.2f}%")

    ax.set_title("Evolución de la Precisión por Época (FatigueEyeCNN)")
    ax.set_xlabel("Épocas de Entrenamiento")
    ax.set_ylabel("Precisión (%)")
    ax.set_xlim(0.5, len(epochs) + 0.5)
    ax.set_ylim(max(50.0, float(min(train_acc.min(), val_acc.min())) - 5.0), 101.0)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_dir / "epocas_vs_precision.png", dpi=200)
    plt.close(fig)


def graficar_curvas_combinadas(df_hist: pd.DataFrame, out_dir: Path) -> None:
    """Genera grafica combinada (Error + Precision lado a lado) ideal para diapositivas."""
    epochs = df_hist["epoch"].to_numpy() + 1
    best_idx = int(np.argmin(df_hist["val_loss"].to_numpy()))
    best_ep = int(epochs[best_idx])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Panel 1: Loss
    axes[0].plot(epochs, df_hist["loss"], color="#2563eb", lw=2.2, marker="o", ms=3.8, label="Entrenamiento")
    axes[0].plot(epochs, df_hist["val_loss"], color="#dc2626", lw=2.2, marker="s", ms=3.8, label="Validación")
    axes[0].axvline(best_ep, color="#059669", ls=":", lw=1.6, label=f"Mejor época ({best_ep})")
    axes[0].set_title("Magnitud de Error (Loss) por Época")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida (Cross-Entropy)")
    axes[0].set_ylim(bottom=0.0)
    axes[0].legend(loc="upper right")

    # Panel 2: Accuracy
    axes[1].plot(epochs, df_hist["accuracy"] * 100.0, color="#2563eb", lw=2.2, marker="o", ms=3.8, label="Entrenamiento")
    axes[1].plot(epochs, df_hist["val_accuracy"] * 100.0, color="#16a34a", lw=2.2, marker="s", ms=3.8, label="Validación")
    axes[1].axvline(best_ep, color="#059669", ls=":", lw=1.6, label=f"Mejor época ({best_ep})")
    axes[1].set_title("Precisión (Accuracy) por Época")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Precisión (%)")
    axes[1].set_ylim(top=101.0)
    axes[1].legend(loc="lower right")

    fig.suptitle("Curvas de Aprendizaje de la Red Neuronal Convolucional (FatigueEyeCNN)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "curvas_entrenamiento_completas.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def graficar_matriz_confusion(cm: np.ndarray, out_dir: Path) -> None:
    """Genera matriz de confusion con conteos absolutos y porcentajes por fila."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = cm / np.maximum(row_sums, 1) * 100.0
    annot = np.array([
        [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(cm.shape[1])]
        for i in range(cm.shape[0])
    ])

    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=200)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.2,
        linecolor="#ffffff",
        xticklabels=CLASS_LABELS_ES,
        yticklabels=CLASS_LABELS_ES,
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Matriz de Confusión — Conjunto de Pruebas Inédito")
    ax.set_xlabel("Predicción del Modelo CNN")
    ax.set_ylabel("Etiqueta Real (Ground Truth)")
    fig.tight_layout()
    fig.savefig(out_dir / "matriz_confusion_pruebas.png", dpi=200)
    plt.close(fig)


def graficar_curva_roc(y_true: np.ndarray, probs: np.ndarray, out_dir: Path) -> float:
    """Genera la curva ROC tomando Ojos Cerrados (clase 0 - Fatiga) como clase positiva."""
    y_pos = (y_true == 0).astype(int)
    scores_pos = probs[:, 0]
    fpr, tpr, _ = roc_curve(y_pos, scores_pos)
    roc_auc = float(auc(fpr, tpr))

    fig, ax = plt.subplots(figsize=(7.8, 5.8), dpi=200)
    ax.plot(fpr, tpr, color="#dc2626", lw=2.5, label=f"FatigueEyeCNN (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#64748b", lw=1.4, linestyle="--", label="Clasificador Aleatorio (AUC = 0.50)")
    ax.fill_between(fpr, tpr, alpha=0.12, color="#dc2626")
    ax.set_title("Curva ROC — Detección de Ojos Cerrados (Pruebas)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR / Sensibilidad)")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "curva_roc_pruebas.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return roc_auc


def graficar_ejemplos_test(
    raw_imgs: list[np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    out_dir: Path,
) -> None:
    """Crea una galeria de 12 imagenes reales del conjunto de prueba con predicciones."""
    rng = np.random.default_rng(42)
    idx_cerr = np.where(y_true == 0)[0]
    idx_abie = np.where(y_true == 1)[0]

    sel_cerr = rng.choice(idx_cerr, size=min(6, len(idx_cerr)), replace=False)
    sel_abie = rng.choice(idx_abie, size=min(6, len(idx_abie)), replace=False)
    seleccion = np.concatenate([sel_cerr, sel_abie])

    fig, axes = plt.subplots(3, 4, figsize=(12.5, 9.2), dpi=180)
    for ax, idx in zip(axes.flat, seleccion):
        ax.imshow(raw_imgs[idx], cmap="gray")
        real_lbl = CLASS_LABELS_SHORT[y_true[idx]]
        pred_lbl = CLASS_LABELS_SHORT[y_pred[idx]]
        conf = probs[idx, y_pred[idx]] * 100.0
        ok = y_true[idx] == y_pred[idx]
        color = "#15803d" if ok else "#b91c1c"
        estado = "CORRECTO" if ok else "ERROR"
        ax.set_title(
            f"Real: {real_lbl}\nPred: {pred_lbl} ({conf:.1f}%)\n[{estado}]",
            fontsize=9.5,
            fontweight="bold",
            color=color,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Ejemplos de Pruebas en Imágenes Inéditas (Sujetos No Vistos en Entrenamiento)", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "ejemplos_predicciones_test.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    configurar_estilo_graficas()

    base_dir = Path(__file__).resolve().parent
    dataset_dir = base_dir.parent.parent / "dataset_imagenes"
    model_path = base_dir.parent / "aplicacion" / "modelos" / "modelo_fatiga_cnn.keras"
    results_dir = base_dir / "resultados"
    graficas_dir = base_dir / "graficas"
    graficas_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Cargando modelo exportado: {model_path}")
    model = keras.models.load_model(model_path)

    print(f"[INFO] Cargando conjunto de pruebas inedito desde: {dataset_dir / 'test'}")
    X_test, y_test, raw_imgs, _ = cargar_conjunto_pruebas(dataset_dir / "test")
    print(f"[OK] Imagenes de prueba cargadas: {len(X_test)}")

    # Evaluacion oficial Keras (loss y accuracy)
    test_loss, test_acc = model.evaluate(X_test, y_test, batch_size=32, verbose=0)

    # Medicion de latencia de inferencia por lote de 2 ojos (1 frame de conductor)
    dummy_pair = X_test[:2]
    _ = model.predict(dummy_pair, verbose=0)  # warmup
    t0 = time.perf_counter()
    n_runs = 30
    for _ in range(n_runs):
        _ = model(dummy_pair, training=False)
    ms_por_frame = round(((time.perf_counter() - t0) / n_runs) * 1000.0, 2)

    probs = model.predict(X_test, batch_size=32, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    cm = confusion_matrix(y_test, y_pred)
    rep_dict = classification_report(y_test, y_pred, target_names=CLASS_NAMES, output_dict=True)
    rep_text = classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4)

    # Graficas de entrenamiento
    hist_csv = results_dir / "training_history.csv"
    if hist_csv.exists():
        df_hist = pd.read_csv(hist_csv)
        graficar_epocas_vs_error(df_hist, graficas_dir)
        graficar_epocas_vs_precision(df_hist, graficas_dir)
        graficar_curvas_combinadas(df_hist, graficas_dir)
        print("[OK] Graficas de epocas vs. error y precision generadas.")

    # Graficas de evaluacion en test
    graficar_matriz_confusion(cm, graficas_dir)
    roc_auc = graficar_curva_roc(y_test, probs, graficas_dir)
    graficar_ejemplos_test(raw_imgs, y_test, y_pred, probs, graficas_dir)

    metrics = {
        "total_imagenes_prueba": int(len(X_test)),
        "test_loss": round(float(test_loss), 5),
        "test_accuracy": round(float(test_acc), 5),
        "test_accuracy_pct": round(float(test_acc) * 100.0, 2),
        "precision_macro": round(float(precision_score(y_test, y_pred, average="macro")), 5),
        "recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 5),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 5),
        "roc_auc_fatiga": round(roc_auc, 5),
        "latencia_inferencia_ms_por_frame_2_ojos": ms_por_frame,
        "matriz_confusion": {
            "etiquetas": CLASS_NAMES,
            "valores": cm.tolist(),
        },
        "reporte_por_clase": rep_dict,
    }

    with open(results_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n=== RESULTADOS EN CONJUNTO DE PRUEBAS INEDITO ===")
    print(f"Imagenes evaluadas : {len(X_test)}")
    print(f"Test Loss          : {test_loss:.5f}")
    print(f"Test Accuracy      : {test_acc * 100:.2f}%")
    print(f"ROC-AUC (Fatiga)   : {roc_auc:.4f}")
    print(f"Latencia (2 ojos)  : {ms_por_frame} ms/frame")
    print("\nReporte de Clasificacion:\n" + rep_text)
    print(f"[OK] Todas las graficas guardadas en: {graficas_dir}")


if __name__ == "__main__":
    main()
