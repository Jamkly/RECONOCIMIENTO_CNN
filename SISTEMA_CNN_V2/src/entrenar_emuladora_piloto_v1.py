"""
Entrenamiento piloto de la CNN emuladora V1.
Compara la misma arquitectura con y sin ponderacion de clases.
El conjunto de prueba se guarda, pero NO se utiliza en entrenamiento
ni en seleccion del modelo.

Ejecutar despues de que la auditoria indique APTO_PARA_ENTRENAR:
    ..\\.venv\\Scripts\\python.exe .\\src\\entrenar_emuladora_piloto_v1.py
"""

from pathlib import Path
import csv
import json
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "datos" / "emuladora" / "piloto_100k_v1"
DATASET_PATH = DATA_DIR / "dataset_piloto_emuladora_v1.npz"

AUDIT_PATH = ROOT / "resultados" / "emuladora" / "piloto_100k_v1" / "auditoria_dataset_emuladora_v1.json"
MAPPING_PATH = ROOT / "resultados" / "emuladora" / "piloto_100k_v1" / "mapa_clases_emuladora_v1.json"

SPLIT_DIR = DATA_DIR / "dividido_v1"
SPLIT_PATH = SPLIT_DIR / "dataset_emuladora_split_v1.npz"
SPLIT_META_PATH = SPLIT_DIR / "metadatos_split_emuladora_v1.json"

MODEL_DIR = ROOT / "modelos" / "emuladora" / "piloto_v1"
RESULT_DIR = ROOT / "resultados" / "emuladora" / "piloto_v1"

SEED = 20261205
EPOCHS = 100
BATCH_SIZE = 128
NUM_CLASSES = 36
CLASS_IDS = np.arange(NUM_CLASSES)


def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(8, 8, 1), name="matriz_8x8"),

        tf.keras.layers.Conv2D(
            32, (3, 3), padding="same", activation="relu",
            kernel_initializer="he_normal", name="conv_1"
        ),
        tf.keras.layers.BatchNormalization(name="bn_1"),

        tf.keras.layers.Conv2D(
            32, (3, 3), padding="same", activation="relu",
            kernel_initializer="he_normal", name="conv_2"
        ),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name="pool_1"),
        tf.keras.layers.Dropout(0.15, name="dropout_conv"),

        tf.keras.layers.Conv2D(
            64, (3, 3), padding="same", activation="relu",
            kernel_initializer="he_normal", name="conv_3"
        ),
        tf.keras.layers.BatchNormalization(name="bn_2"),

        tf.keras.layers.Flatten(name="flatten"),
        tf.keras.layers.Dense(
            96, activation="relu",
            kernel_initializer="he_normal", name="dense_1"
        ),
        tf.keras.layers.Dropout(0.30, name="dropout_dense"),
        tf.keras.layers.Dense(
            NUM_CLASSES, activation="softmax", name="salida_36_clases"
        )
    ], name="CNN_EMULADORA_8x8_V1")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def load_and_split():
    if not AUDIT_PATH.exists():
        raise FileNotFoundError(
            "No existe el reporte de auditoria. Ejecuta primero "
            "auditar_dataset_emuladora_v1.py."
        )

    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        audit = json.load(f)

    if audit.get("estado") != "APTO_PARA_ENTRENAR":
        raise RuntimeError(
            "El dataset no esta aprobado por auditoria. "
            "No se iniciara el entrenamiento."
        )

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X"]
        y = data["y"].astype(np.int64)
        address = data["direccion_real"]
        distance = data["distancia_minima"]
        tie = data["empate"]
        winners = data["cantidad_ganadores"]

    n = len(y)
    indices = np.arange(n)

    # 70% entrenamiento, 15% validacion y 15% prueba.
    # La estratificacion conserva la distribucion de las 36 clases.
    idx_train, idx_temp = train_test_split(
        indices,
        test_size=0.30,
        random_state=SEED,
        stratify=y
    )
    idx_val, idx_test = train_test_split(
        idx_temp,
        test_size=0.50,
        random_state=SEED + 1,
        stratify=y[idx_temp]
    )

    if (
        len(np.intersect1d(idx_train, idx_val)) or
        len(np.intersect1d(idx_train, idx_test)) or
        len(np.intersect1d(idx_val, idx_test))
    ):
        raise RuntimeError("Hay indices repetidos entre los conjuntos.")

    # Verificacion adicional de matrices duplicadas entre conjuntos.
    flat = X.reshape(n, 64)
    train_keys = {row.tobytes() for row in flat[idx_train]}
    val_keys = {row.tobytes() for row in flat[idx_val]}
    test_keys = {row.tobytes() for row in flat[idx_test]}

    if train_keys.intersection(val_keys) or train_keys.intersection(test_keys) or val_keys.intersection(test_keys):
        raise RuntimeError("Se detectaron matrices duplicadas entre conjuntos.")

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        SPLIT_PATH,
        X_train=X[idx_train],
        y_train=y[idx_train],
        direccion_train=address[idx_train],
        distancia_train=distance[idx_train],
        empate_train=tie[idx_train],
        ganadores_train=winners[idx_train],

        X_val=X[idx_val],
        y_val=y[idx_val],
        direccion_val=address[idx_val],
        distancia_val=distance[idx_val],
        empate_val=tie[idx_val],
        ganadores_val=winners[idx_val],

        X_test=X[idx_test],
        y_test=y[idx_test],
        direccion_test=address[idx_test],
        distancia_test=distance[idx_test],
        empate_test=tie[idx_test],
        ganadores_test=winners[idx_test],

        indices_train=idx_train,
        indices_val=idx_val,
        indices_test=idx_test
    )

    counts = {}
    for name, idx in (
        ("entrenamiento", idx_train),
        ("validacion", idx_val),
        ("prueba_reservada", idx_test)
    ):
        class_counts = np.bincount(y[idx], minlength=NUM_CLASSES)
        counts[name] = {
            str(c): int(class_counts[c]) for c in range(NUM_CLASSES)
        }

    metadata = {
        "version": "B3-split-v1",
        "semilla": SEED,
        "proporciones": {
            "entrenamiento": len(idx_train) / n,
            "validacion": len(idx_val) / n,
            "prueba": len(idx_test) / n
        },
        "cantidades": {
            "total": n,
            "entrenamiento": len(idx_train),
            "validacion": len(idx_val),
            "prueba_reservada": len(idx_test)
        },
        "duplicados_entre_conjuntos": 0,
        "conteos_por_clase": counts,
        "nota": "El conjunto de prueba se reserva y no se usa en entrenamiento ni seleccion."
    }

    with open(SPLIT_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=4)

    return metadata


def class_weights_from_training(y_train):
    counts = np.bincount(y_train, minlength=NUM_CLASSES)
    if np.any(counts == 0):
        raise ValueError("Una clase no tiene muestras en entrenamiento.")

    total = len(y_train)
    return {
        int(cls): float(total / (NUM_CLASSES * counts[cls]))
        for cls in range(NUM_CLASSES)
    }


def plot_history(history, name, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history.history["accuracy"], label="Entrenamiento")
    axes[0].plot(history.history["val_accuracy"], label="Validacion")
    axes[0].set_title("Exactitud")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Entrenamiento")
    axes[1].plot(history.history["val_loss"], label="Validacion")
    axes[1].set_title("Perdida")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()

    fig.suptitle(f"Entrenamiento CNN emuladora - {name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def evaluate_validation(model, X_val, y_val, address_val, tie_val, address_map):
    probabilities = model.predict(X_val, batch_size=512, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    correct = predictions == y_val
    tie_mask = tie_val.astype(bool)
    no_tie_mask = ~tie_mask

    predicted_addresses = address_map[predictions]
    address_accuracy = float(np.mean(predicted_addresses == address_val))

    report = classification_report(
        y_val,
        predictions,
        labels=CLASS_IDS,
        output_dict=True,
        zero_division=0
    )

    return {
        "muestras_validacion": int(len(y_val)),
        "accuracy": float(accuracy_score(y_val, predictions)),
        "accuracy_direccion": address_accuracy,
        "balanced_accuracy": float(balanced_accuracy_score(y_val, predictions)),
        "macro_precision": float(precision_score(
            y_val, predictions, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_val, predictions, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_val, predictions, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_val, predictions, average="weighted", zero_division=0
        )),
        "accuracy_con_empate": (
            float(np.mean(correct[tie_mask])) if np.any(tie_mask) else None
        ),
        "muestras_con_empate": int(np.sum(tie_mask)),
        "accuracy_sin_empate": (
            float(np.mean(correct[no_tie_mask])) if np.any(no_tie_mask) else None
        ),
        "muestras_sin_empate": int(np.sum(no_tie_mask)),
        "reporte_por_clase": report
    }


def train_variant(name, X_train, y_train, X_val, y_val,
                  address_val, tie_val, address_map, class_weight):
    print("\n" + "=" * 72)
    print("ENTRENAMIENTO:", name.upper())
    print("=" * 72)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    model = build_model()
    model_dir = MODEL_DIR / name
    result_dir = RESULT_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / f"cnn_emuladora_{name}_v1.keras"
    history_path = result_dir / f"historial_{name}_v1.json"
    plot_path = result_dir / f"curvas_{name}_v1.png"
    summary_path = result_dir / f"validacion_{name}_v1.json"
    csv_path = result_dir / f"registro_{name}_v1.csv"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.CSVLogger(str(csv_path))
    ]

    start = time.perf_counter()
    history = model.fit(
        X_train.astype(np.float32),
        y_train,
        validation_data=(X_val.astype(np.float32), y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )
    training_seconds = time.perf_counter() - start

    # Guardar exactamente los pesos restaurados de la mejor epoca.
    model.save(model_path)

    metrics = evaluate_validation(
        model,
        X_val.astype(np.float32),
        y_val,
        address_val,
        tie_val,
        address_map
    )

    history_data = {
        key: [float(v) for v in values]
        for key, values in history.history.items()
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_data, f, indent=4)

    plot_history(history, name, plot_path)

    result = {
        "variante": name,
        "ponderacion_clases": class_weight is not None,
        "epocas_ejecutadas": int(len(history.history["loss"])),
        "mejor_val_loss": float(min(history.history["val_loss"])),
        "tiempo_entrenamiento_segundos": float(training_seconds),
        "modelo": str(model_path),
        "grafica": str(plot_path),
        "historial": str(history_path),
        "metricas_validacion": metrics
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

    print("\nRESULTADOS DE VALIDACION")
    for key in (
        "accuracy", "accuracy_direccion", "balanced_accuracy",
        "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
        "accuracy_con_empate", "accuracy_sin_empate"
    ):
        print(f"{key}: {metrics[key]}")

    print("Tiempo:", f"{training_seconds:.2f} s")
    print("Modelo:", model_path)

    return result


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CNN EMULADORA V1 - ENTRENAMIENTO PILOTO")
    print("=" * 72)
    print("Dataset:", DATASET_PATH)
    print("Arquitectura: CNN 8x8, 36 clases")
    print("Epocas maximas:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Division: 70% / 15% / 15%")
    print("El conjunto de prueba permanecera reservado.")

    split_metadata = load_and_split()

    with np.load(SPLIT_PATH, allow_pickle=False) as data:
        X_train = data["X_train"].astype(np.float32)
        y_train = data["y_train"].astype(np.int64)
        X_val = data["X_val"].astype(np.float32)
        y_val = data["y_val"].astype(np.int64)
        address_val = data["direccion_val"]
        tie_val = data["empate_val"]

    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    address_map = np.zeros(NUM_CLASSES, dtype=np.uint16)
    for item in mapping:
        address_map[int(item["etiqueta"])] = int(item["direccion_real"])

    weights = class_weights_from_training(y_train)

    # Experimento A: misma arquitectura, sin ponderar las clases.
    result_unweighted = train_variant(
        "sin_pesos",
        X_train, y_train, X_val, y_val,
        address_val, tie_val, address_map,
        class_weight=None
    )

    # Experimento B: misma arquitectura, con pesos calculados solo en train.
    result_weighted = train_variant(
        "con_pesos",
        X_train, y_train, X_val, y_val,
        address_val, tie_val, address_map,
        class_weight=weights
    )

    # Seleccion preliminar usando exclusivamente validacion.
    candidates = [
        ("sin_pesos", result_unweighted),
        ("con_pesos", result_weighted)
    ]
    candidates.sort(
        key=lambda item: (
            item[1]["metricas_validacion"]["macro_f1"],
            item[1]["metricas_validacion"]["accuracy_con_empate"] or 0.0,
            item[1]["metricas_validacion"]["accuracy"]
        ),
        reverse=True
    )
    selected_name, selected_result = candidates[0]

    final_summary = {
        "version": "B3-entrenamiento-piloto-v1",
        "dataset": str(DATASET_PATH),
        "split": str(SPLIT_PATH),
        "split_metadata": split_metadata,
        "configuracion": {
            "semilla": SEED,
            "epocas_maximas": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate_inicial": 0.001,
            "optimizador": "Adam",
            "perdida": "sparse_categorical_crossentropy",
            "entrada": "float32 0/1; no dividir entre 255",
            "seleccion": "macro_f1 de validacion; desempate por accuracy en muestras empatadas y accuracy total",
            "conjunto_prueba_utilizado": False
        },
        "pesos_clase": {str(k): v for k, v in weights.items()},
        "resultados": {
            "sin_pesos": result_unweighted,
            "con_pesos": result_weighted
        },
        "seleccion_preliminar": {
            "variante": selected_name,
            "modelo": selected_result["modelo"],
            "criterio": "Seleccion basada exclusivamente en validacion. No se evaluo el conjunto de prueba."
        }
    }

    summary_path = RESULT_DIR / "resumen_entrenamiento_emuladora_piloto_v1.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=4)

    with open(RESULT_DIR / "modelo_seleccionado_v1.json", "w", encoding="utf-8") as f:
        json.dump(final_summary["seleccion_preliminar"], f, ensure_ascii=False, indent=4)

    print("\n" + "=" * 72)
    print("ENTRENAMIENTO PILOTO COMPLETADO")
    print("=" * 72)
    print("Variante seleccionada por validacion:", selected_name)
    print("Modelo:", selected_result["modelo"])
    print("Resumen:", summary_path)
    print("\nEl conjunto de prueba sigue reservado. No se ha evaluado.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
