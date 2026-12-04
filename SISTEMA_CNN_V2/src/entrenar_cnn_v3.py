"""Entrenamiento offline de las CNN V3 para caracteres 8x8.

Entrena las arquitecturas compacta y amplia/profunda con las mismas
particiones, hiperparametros y pesos por clase. El conjunto de prueba
se reserva para la etapa de evaluacion y NO se utiliza aqui.
"""

from pathlib import Path
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from modelo_cnn import crear_modelo, NUM_CLASSES, IMG_SHAPE, CLASS_NAMES


# ---------------------------------------------------------------------
# RUTAS Y CONFIGURACION
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "datos" / "reconocimiento" / "v3" / "dataset_reconocimiento_v3.npz"
MODEL_DIR = ROOT / "modelos" / "v3"
RESULT_DIR = ROOT / "resultados" / "reconocimiento" / "v3" / "etapa8"

SEED = 42
EPOCHS = 100
BATCH_SIZE = 32
INITIAL_LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 12
REDUCE_LR_PATIENCE = 5
MIN_LEARNING_RATE = 1e-6

ARCHITECTURES = ("compacta", "profunda")


# ---------------------------------------------------------------------
# CARGA Y VALIDACION DEL DATASET
# ---------------------------------------------------------------------
def cargar_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"No se encontro el dataset V3: {DATASET_PATH}")

    required = {"X_train", "y_train", "X_val", "y_val", "X_test", "y_test"}
    with np.load(DATASET_PATH, allow_pickle=False) as data:
        missing = sorted(required.difference(data.files))
        if missing:
            raise ValueError(f"Faltan arrays en el NPZ: {missing}")

        # Solo cargamos entrenamiento y validacion. X_test e y_test quedan
        # reservados para la etapa 9 y no se consultan durante este script.
        X_train = data["X_train"].astype(np.float32)
        y_train = data["y_train"].astype(np.int32)
        X_val = data["X_val"].astype(np.float32)
        y_val = data["y_val"].astype(np.int32)

    validar_particion("ENTRENAMIENTO", X_train, y_train)
    validar_particion("VALIDACION", X_val, y_val)

    print("Dataset V3 cargado correctamente.")
    print(f"  Entrenamiento: X={X_train.shape}, y={y_train.shape}")
    print(f"  Validacion:    X={X_val.shape}, y={y_val.shape}")
    print("  Prueba:        RESERVADA para la etapa 9 (no se utiliza ahora)")
    print("  Tipo de entrada: float32, valores 0 y 1; sin dividir entre 255")

    return X_train, y_train, X_val, y_val


def validar_particion(nombre, X, y):
    if X.ndim != 4 or X.shape[1:] != IMG_SHAPE:
        raise ValueError(f"{nombre}: forma de X incorrecta: {X.shape}")
    if y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError(f"{nombre}: dimensiones incompatibles: X={X.shape}, y={y.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"{nombre}: existen valores no finitos en X")
    if not np.isin(X, (0.0, 1.0)).all():
        raise ValueError(f"{nombre}: X debe contener solamente 0 y 1")
    if y.min() < 0 or y.max() >= NUM_CLASSES:
        raise ValueError(f"{nombre}: etiquetas fuera del rango 0 a {NUM_CLASSES - 1}")
    present = np.unique(y)
    if len(present) != NUM_CLASSES:
        raise ValueError(f"{nombre}: se esperaban 36 clases y se encontraron {len(present)}")


def calcular_pesos_clase(y_train):
    counts = np.bincount(y_train, minlength=NUM_CLASSES)
    if np.any(counts == 0):
        missing = np.where(counts == 0)[0].tolist()
        raise ValueError(f"Hay clases sin muestras en entrenamiento: {missing}")

    total = len(y_train)
    weights = total / (NUM_CLASSES * counts.astype(np.float64))
    class_weight = {int(i): float(weights[i]) for i in range(NUM_CLASSES)}
    return counts, class_weight


# ---------------------------------------------------------------------
# GRAFICAS E INFORMES
# ---------------------------------------------------------------------
def guardar_grafica(history, architecture):
    hist = history.history
    epochs_ran = range(1, len(hist.get("loss", [])) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs_ran, hist.get("accuracy", []), label="Entrenamiento")
    axes[0].plot(epochs_ran, hist.get("val_accuracy", []), label="Validacion")
    axes[0].set_title("Precision (accuracy)")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Precision")
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs_ran, hist.get("loss", []), label="Entrenamiento")
    axes[1].plot(epochs_ran, hist.get("val_loss", []), label="Validacion")
    axes[1].set_title("Perdida (loss)")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("Perdida")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(f"Entrenamiento CNN V3 - {architecture.upper()}")
    fig.tight_layout()
    output = RESULT_DIR / f"curvas_{architecture}_v3.png"
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output


def guardar_historial(history, architecture):
    serializable = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    output = RESULT_DIR / f"historial_{architecture}_v3.json"
    output.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def escribir_resumen(resumen):
    output = RESULT_DIR / "resumen_entrenamiento_v3.json"
    output.write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


# ---------------------------------------------------------------------
# ENTRENAMIENTO DE UNA ARQUITECTURA
# ---------------------------------------------------------------------
def entrenar_arquitectura(nombre, X_train, y_train, X_val, y_val, class_weight):
    print("\n" + "=" * 72)
    print(f"ENTRENAMIENTO CNN: {nombre.upper()}")
    print("=" * 72)

    # Reinicia el estado de Keras y aplica la misma semilla para que ambas
    # arquitecturas comiencen bajo condiciones reproducibles.
    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    model = crear_modelo(nombre, learning_rate=INITIAL_LEARNING_RATE)
    model_path = MODEL_DIR / f"cnn_{nombre}_v3.keras"
    csv_path = RESULT_DIR / f"registro_{nombre}_v3.csv"

    print(f"Modelo: {model.name}")
    print(f"Parametros: {model.count_params():,}")
    print(f"Epocas maximas: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate inicial: {INITIAL_LEARNING_RATE}")
    print("Balanceo: pesos por clase")
    print("Monitoreo: val_loss")
    print(f"Guardado del mejor modelo: {model_path}")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=MIN_LEARNING_RATE,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(csv_path), append=False),
        keras.callbacks.TerminateOnNaN(),
    ]

    start = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )
    elapsed = time.perf_counter() - start

    if not model_path.exists():
        raise RuntimeError(f"No se guardo el mejor modelo de {nombre}")

    # Carga el checkpoint seleccionado por menor val_loss y mide solamente
    # el conjunto de validacion. El conjunto de prueba sigue reservado.
    best_model = keras.models.load_model(model_path)
    val_metrics = best_model.evaluate(X_val, y_val, batch_size=BATCH_SIZE, verbose=0, return_dict=True)

    val_losses = history.history.get("val_loss", [])
    if not val_losses:
        raise RuntimeError(f"No se registraron metricas de validacion para {nombre}")
    best_epoch = int(np.argmin(val_losses)) + 1

    plot_path = guardar_grafica(history, nombre)
    history_path = guardar_historial(history, nombre)

    result = {
        "arquitectura": nombre,
        "nombre_modelo": best_model.name,
        "parametros": int(best_model.count_params()),
        "epocas_ejecutadas": len(history.history.get("loss", [])),
        "mejor_epoca_por_val_loss": best_epoch,
        "mejor_val_loss_historial": float(val_losses[best_epoch - 1]),
        "evaluacion_modelo_guardado_validacion": {
            key: float(value) for key, value in val_metrics.items()
        },
        "tiempo_entrenamiento_segundos": float(elapsed),
        "modelo_guardado": str(model_path),
        "grafica": str(plot_path),
        "historial_json": str(history_path),
        "registro_csv": str(csv_path),
    }

    print("\nRESULTADO DE ESTA ARQUITECTURA")
    print(f"Mejor epoca: {best_epoch}")
    print(f"Epocas ejecutadas: {result['epocas_ejecutadas']}")
    print(f"Val loss del modelo guardado: {val_metrics.get('loss', float('nan')):.6f}")
    print(f"Val accuracy del modelo guardado: {val_metrics.get('accuracy', float('nan')):.4%}")
    print(f"Tiempo: {elapsed:.2f} s")
    print(f"Modelo: {model_path}")
    print(f"Grafica: {plot_path}")

    return result


# ---------------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------
def main():
    print("=" * 72)
    print("ETAPA 8 - ENTRENAMIENTO OFFLINE DE CNN V3")
    print("=" * 72)
    print("Se entrenaran dos arquitecturas con las mismas condiciones.")
    print("IMPORTANTE: el conjunto de prueba NO se utilizara en esta etapa.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = cargar_dataset()
    counts, class_weight = calcular_pesos_clase(y_train)

    print("\nDISTRIBUCION DE ENTRENAMIENTO Y PESOS DE CLASE")
    print("Clase | Caracter | Muestras | Peso")
    print("-" * 48)
    for class_id in range(NUM_CLASSES):
        print(
            f"{class_id:5d} | {CLASS_NAMES[class_id]:8s} | "
            f"{counts[class_id]:8d} | {class_weight[class_id]:.4f}"
        )

    resumen = {
        "etapa": "8 - entrenamiento offline",
        "dataset": str(DATASET_PATH),
        "conjunto_prueba_utilizado": False,
        "configuracion": {
            "semilla": SEED,
            "epocas_maximas": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate_inicial": INITIAL_LEARNING_RATE,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "reduce_lr_patience": REDUCE_LR_PATIENCE,
            "min_learning_rate": MIN_LEARNING_RATE,
            "balanceo": "class_weight calculado sobre y_train",
            "entrada": "float32 0/1; no dividir entre 255",
        },
        "resultados": {},
    }
    resumen_path = escribir_resumen(resumen)

    for architecture in ARCHITECTURES:
        result = entrenar_arquitectura(
            architecture, X_train, y_train, X_val, y_val, class_weight
        )
        resumen["resultados"][architecture] = result
        resumen_path = escribir_resumen(resumen)

    print("\n" + "=" * 72)
    print("ETAPA 8 - ENTRENAMIENTO DE AMBAS CNN COMPLETADO")
    print("=" * 72)
    for architecture in ARCHITECTURES:
        r = resumen["resultados"][architecture]
        metrics = r["evaluacion_modelo_guardado_validacion"]
        print(
            f"{architecture.upper():10s} | "
            f"val_accuracy={metrics.get('accuracy', float('nan')):.4%} | "
            f"val_loss={metrics.get('loss', float('nan')):.6f} | "
            f"epoca={r['mejor_epoca_por_val_loss']} | "
            f"tiempo={r['tiempo_entrenamiento_segundos']:.2f}s"
        )
    print(f"\nResumen general: {resumen_path}")
    print(f"Modelos guardados en: {MODEL_DIR}")
    print(f"Resultados guardados en: {RESULT_DIR}")
    print("El conjunto de prueba permanece intacto para la etapa 9.")


if __name__ == "__main__":
    main()
