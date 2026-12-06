"""
02_entrenar_cnn.py
Diseno, construccion, entrenamiento y exportacion de la Red Neuronal
Convolucional (FatigueEyeCNN) sobre el MRL Eye Dataset completo oficial
(84,898 imagenes reales de 37 sujetos distintos, sin fuga de identidad).

Entradas:
    ../../dataset_imagenes/{train,validation}/{ojos_cerrados,ojos_abiertos}

Salidas:
    ../aplicacion/modelos/modelo_fatiga_cnn.keras
    ../aplicacion/modelos/modelo_fatiga_cnn.h5
    ../aplicacion/modelos/model_metadata.json
    ./resultados/training_history.csv
    ./resultados/training_summary.json
    ./resultados/model_summary.txt
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Configuracion reproducible
SEED = 42
IMG_SIZE = 48
BATCH_SIZE = 128
EPOCHS = 18
LEARNING_RATE = 1.2e-3
CLASS_NAMES = ["ojos_cerrados", "ojos_abiertos"]


def configurar_semillas(seed: int = SEED) -> None:
    """Fija las semillas aleatorias para reproducibilidad del entrenamiento."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def preprocesar_imagen_ocular(img_gray: np.ndarray, img_size: int = IMG_SIZE) -> np.ndarray:
    """
    Aplica ecualizacion local de contraste CLAHE, redimensiona a 48x48
    y devuelve matriz uint8 (normalizada en pipeline a float32 [0, 1]).
    """
    if img_gray.ndim == 3:
        img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    img_eq = clahe.apply(img_gray)
    img_resized = cv2.resize(img_eq, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return np.expand_dims(img_resized, axis=-1)


def _leer_y_preprocesar(args: tuple[str, int]) -> tuple[np.ndarray | None, int]:
    path_str, class_idx = args
    img = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None, class_idx
    return preprocesar_imagen_ocular(img, IMG_SIZE), class_idx


def cargar_particion(split_dir: Path, class_names: list[str] = CLASS_NAMES) -> tuple[np.ndarray, np.ndarray]:
    """Carga en paralelo todas las imagenes de una particion (train/validation)."""
    tareas: list[tuple[str, int]] = []
    for class_idx, cls_name in enumerate(class_names):
        cls_dir = split_dir / cls_name
        for path in sorted(cls_dir.glob("*.png")):
            tareas.append((str(path), class_idx))

    imagenes = []
    etiquetas = []
    with ThreadPoolExecutor(max_workers=min(12, (os.cpu_count() or 4) + 2)) as ex:
        for img_arr, lbl in ex.map(_leer_y_preprocesar, tareas, chunksize=64):
            if img_arr is not None:
                imagenes.append(img_arr)
                etiquetas.append(lbl)

    X = np.array(imagenes, dtype=np.float32) / 255.0
    y = np.array(etiquetas, dtype=np.int32)
    return X, y


def construir_pipeline_aumentacion() -> keras.Sequential:
    """Modulo de Data Augmentation solo activo durante el entrenamiento."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.06, fill_mode="nearest"),
            layers.RandomZoom((-0.10, 0.10), fill_mode="nearest"),
            layers.RandomTranslation(0.06, 0.06, fill_mode="nearest"),
            layers.RandomContrast(0.20),
        ],
        name="data_augmentation",
    )


def crear_dataset_tf(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = BATCH_SIZE,
    entrenamiento: bool = False,
) -> tf.data.Dataset:
    """Construye un tf.data.Dataset optimizado con mezcla y aumentacion en linea."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if entrenamiento:
        aug = construir_pipeline_aumentacion()
        ds = ds.shuffle(buffer_size=min(len(X), 20000), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.batch(batch_size)
        ds = ds.map(
            lambda imgs, lbls: (tf.clip_by_value(aug(imgs, training=True), 0.0, 1.0), lbls),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    else:
        ds = ds.batch(batch_size)
    return ds.prefetch(tf.data.AUTOTUNE)


def construir_modelo_cnn(input_shape: tuple[int, int, int] = (IMG_SIZE, IMG_SIZE, 1), num_classes: int = 2) -> keras.Model:
    """
    Disena y compila la Red Neuronal Convolucional (FatigueEyeCNN) de 4 bloques
    convolucionales (24 -> 48 -> 96 -> 160 filtros 3x3) con BatchNormalization,
    ReLU, MaxPooling2D, Dropout progresivo, GlobalAveragePooling2D y cabezal
    denso con salida Softmax.
    """
    inputs = keras.Input(shape=input_shape, name="entrada_ojo_48x48")

    # Bloque Convolucional 1 (48x48 -> 24x24, 24 filtros)
    x = layers.Conv2D(24, (3, 3), padding="same", use_bias=False, name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Activation("relu", name="relu1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.15, name="drop1")(x)

    # Bloque Convolucional 2 (24x24 -> 12x12, 48 filtros)
    x = layers.Conv2D(48, (3, 3), padding="same", use_bias=False, name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.Activation("relu", name="relu2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.20, name="drop2")(x)

    # Bloque Convolucional 3 (12x12 -> 6x6, 96 filtros)
    x = layers.Conv2D(96, (3, 3), padding="same", use_bias=False, name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Activation("relu", name="relu3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.25, name="drop3")(x)

    # Bloque Convolucional 4 (6x6 -> vector 160)
    x = layers.Conv2D(160, (3, 3), padding="same", use_bias=False, name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.Activation("relu", name="relu4")(x)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)

    # Cabezal de Clasificacion Totalmente Conectado
    x = layers.Dense(96, use_bias=False, name="dense_96")(x)
    x = layers.BatchNormalization(name="bn_dense")(x)
    x = layers.Activation("relu", name="relu_dense")(x)
    x = layers.Dropout(0.35, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="salida_softmax")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="FatigueEyeCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def exportar_modelo(model: keras.Model, models_dir: Path, metadata: dict) -> dict:
    """Exporta el modelo entrenado a formato nativo Keras (.keras) y HDF5 (.h5)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    keras_path = models_dir / "modelo_fatiga_cnn.keras"
    h5_path = models_dir / "modelo_fatiga_cnn.h5"
    meta_path = models_dir / "model_metadata.json"

    model.save(keras_path)
    model.save(h5_path)

    metadata["archivos_exportados"] = {
        "keras": {
            "ruta": str(keras_path.name),
            "tamano_mb": round(keras_path.stat().st_size / (1024 * 1024), 2),
        },
        "h5": {
            "ruta": str(h5_path.name),
            "tamano_mb": round(h5_path.stat().st_size / (1024 * 1024), 2),
        },
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[OK] Modelo exportado (.keras): {keras_path} ({metadata['archivos_exportados']['keras']['tamano_mb']} MB)")
    print(f"[OK] Modelo exportado (.h5)   : {h5_path} ({metadata['archivos_exportados']['h5']['tamano_mb']} MB)")
    return metadata


def main():
    configurar_semillas(SEED)

    base_dir = Path(__file__).resolve().parent
    dataset_dir = base_dir.parent.parent / "dataset_imagenes"
    models_dir = base_dir.parent / "aplicacion" / "modelos"
    results_dir = base_dir / "resultados"
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    print("[INFO] Cargando imagenes de entrenamiento y validacion en paralelo...")
    X_train, y_train = cargar_particion(dataset_dir / "train")
    X_val, y_val = cargar_particion(dataset_dir / "validation")
    print(f"[OK] Train: {X_train.shape} | Validation: {X_val.shape} (cargado en {time.perf_counter()-t_load:.1f} s)")

    counts = np.bincount(y_train)
    total_tr = len(y_train)
    class_weight = {i: float(total_tr / (len(CLASS_NAMES) * counts[i])) for i in range(len(CLASS_NAMES))}
    print(f"[INFO] Pesos de clase: {class_weight}")

    ds_train = crear_dataset_tf(X_train, y_train, batch_size=BATCH_SIZE, entrenamiento=True)
    ds_val = crear_dataset_tf(X_val, y_val, batch_size=BATCH_SIZE, entrenamiento=False)

    model = construir_modelo_cnn()
    summary_lines = []
    model.summary(print_fn=lambda line: summary_lines.append(line))
    summary_text = "\n".join(summary_lines)
    print(summary_text)
    with open(results_dir / "model_summary.txt", "w", encoding="utf-8") as f:
        f.write(summary_text + "\n")

    checkpoint_path = models_dir / "modelo_fatiga_cnn.keras"
    csv_log_path = results_dir / "training_history.csv"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(csv_log_path), separator=",", append=False),
    ]

    t0 = time.perf_counter()
    print(f"[INFO] Iniciando entrenamiento sobre {len(X_train):,} imagenes por hasta {EPOCHS} epocas...")
    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)

    hist = history.history
    val_losses = [float(v) for v in hist["val_loss"]]
    best_epoch = int(np.argmin(val_losses)) + 1

    metadata = {
        "nombre_modelo": "FatigueEyeCNN",
        "framework": f"TensorFlow {tf.__version__} / Keras {keras.__version__}",
        "input_shape": [IMG_SIZE, IMG_SIZE, 1],
        "preprocesamiento": f"Escala de grises + CLAHE (clipLimit=2.0, tileGridSize=4x4) + Resize {IMG_SIZE}x{IMG_SIZE} + Normalizacion [0,1]",
        "clases": CLASS_NAMES,
        "clases_legibles": {
            "0": "Ojos Cerrados (Fatiga / Microsueno)",
            "1": "Ojos Abiertos (Conductor Alerta)",
        },
        "hiperparametros": {
            "batch_size": BATCH_SIZE,
            "epocas_maximas": EPOCHS,
            "epocas_ejecutadas": len(val_losses),
            "mejor_epoca": best_epoch,
            "learning_rate_inicial": LEARNING_RATE,
            "optimizador": "Adam",
            "funcion_perdida": "SparseCategoricalCrossentropy",
            "semilla": SEED,
        },
        "parametros_totales": int(model.count_params()),
        "datos_entrenamiento": int(len(X_train)),
        "datos_validacion": int(len(X_val)),
        "tiempo_entrenamiento_seg": elapsed_sec,
        "metricas_mejor_epoca": {
            "train_loss": round(float(hist["loss"][best_epoch - 1]), 5),
            "train_accuracy": round(float(hist["accuracy"][best_epoch - 1]), 5),
            "val_loss": round(float(hist["val_loss"][best_epoch - 1]), 5),
            "val_accuracy": round(float(hist["val_accuracy"][best_epoch - 1]), 5),
        },
    }

    best_model = keras.models.load_model(checkpoint_path)
    metadata = exportar_modelo(best_model, models_dir, metadata)

    with open(results_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN DE ENTRENAMIENTO ===")
    print(json.dumps(metadata["metricas_mejor_epoca"], indent=2))
    print(f"Mejor epoca: {best_epoch}/{len(val_losses)} | Tiempo total: {elapsed_sec} s")


if __name__ == "__main__":
    main()
