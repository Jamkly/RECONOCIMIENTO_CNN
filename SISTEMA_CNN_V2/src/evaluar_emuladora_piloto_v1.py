"""
B3.4 - Evaluacion final de la CNN emuladora V1 (sin pesos).

Este programa:
- Carga el modelo ya entrenado; NO entrena ni modifica sus pesos.
- Lee exclusivamente el conjunto de prueba reservado del split guardado.
- Calcula metricas generales, por clase, por direccion EPROM y por empates.
- Guarda matrices de confusion, reportes y predicciones.

Ejecutar desde la raiz del proyecto SISTEMA_CNN_V2:
    ..\\.venv\\Scripts\\python.exe .\\src\\evaluar_emuladora_piloto_v1.py
"""

from pathlib import Path
import csv
import json
import time

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# RUTAS DEL PROYECTO
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

SPLIT_PATH = (
    ROOT / "datos" / "emuladora" / "piloto_100k_v1"
    / "dividido_v1" / "dataset_emuladora_split_v1.npz"
)

SPLIT_META_PATH = (
    ROOT / "datos" / "emuladora" / "piloto_100k_v1"
    / "dividido_v1" / "metadatos_split_emuladora_v1.json"
)

MAPPING_PATH = (
    ROOT / "resultados" / "emuladora" / "piloto_100k_v1"
    / "mapa_clases_emuladora_v1.json"
)

MODEL_PATH = (
    ROOT / "modelos" / "emuladora" / "piloto_v1"
    / "sin_pesos" / "cnn_emuladora_sin_pesos_v1.keras"
)

RESULT_DIR = (
    ROOT / "resultados" / "emuladora" / "piloto_v1"
    / "evaluacion_final_sin_pesos"
)

NUM_CLASSES = 36
CLASS_IDS = np.arange(NUM_CLASSES)
EXPECTED_TEST_SAMPLES = 15000
BATCH_SIZE = 512


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def load_class_mapping():
    if not MAPPING_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el mapa de clases: {MAPPING_PATH}"
        )

    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    if not isinstance(mapping, list) or len(mapping) != NUM_CLASSES:
        raise ValueError(
            "El mapa de clases debe ser una lista con exactamente 36 elementos."
        )

    mapping = sorted(mapping, key=lambda item: int(item["etiqueta"]))

    labels = np.asarray(
        [int(item["etiqueta"]) for item in mapping],
        dtype=np.int64
    )
    if not np.array_equal(labels, CLASS_IDS):
        raise ValueError("Las etiquetas del mapa no son exactamente 0..35.")

    class_names = [str(item["caracter"]) for item in mapping]
    address_map = np.asarray(
        [int(item["direccion_real"]) for item in mapping],
        dtype=np.uint16
    )

    if len(set(class_names)) != NUM_CLASSES:
        raise ValueError("Hay caracteres repetidos en el mapa de clases.")
    if len(np.unique(address_map)) != NUM_CLASSES:
        raise ValueError("Hay direcciones EPROM repetidas en el mapa.")

    return class_names, address_map


def save_confusion_plot(matrix, class_names, output_path, normalized=False):
    if normalized:
        row_totals = matrix.sum(axis=1, keepdims=True)
        display_matrix = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=np.float64),
            where=row_totals != 0
        )
        title = "Matriz de confusion normalizada - Prueba"
        colorbar_label = "Proporcion"
        vmax = 1.0
    else:
        display_matrix = matrix
        title = "Matriz de confusion - Prueba"
        colorbar_label = "Cantidad de muestras"
        vmax = None

    fig, ax = plt.subplots(figsize=(17, 15))
    image = ax.imshow(
        display_matrix,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=vmax
    )
    fig.colorbar(image, ax=ax, label=colorbar_label)

    positions = np.arange(NUM_CLASSES)
    ax.set_xticks(positions)
    ax.set_yticks(positions)
    ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticklabels(class_names)

    ax.set_xlabel("Caracter predicho")
    ax.set_ylabel("Caracter real")
    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_csv(matrix, class_names, output_path):
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Real / Predicho"] + class_names)

        for index, row in enumerate(matrix):
            writer.writerow([class_names[index]] + row.astype(int).tolist())


def save_class_report(report, class_names, address_map, output_path):
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "etiqueta",
            "caracter",
            "direccion_eprom",
            "precision",
            "recall",
            "f1_score",
            "soporte"
        ])

        for label, character in enumerate(class_names):
            metrics = report[character]
            writer.writerow([
                label,
                character,
                int(address_map[label]),
                metrics["precision"],
                metrics["recall"],
                metrics["f1-score"],
                int(metrics["support"])
            ])


def save_predictions(
    predictions,
    confidence,
    y_test,
    address_test,
    distance_test,
    tie_test,
    winners_test,
    original_indices,
    class_names,
    address_map,
    output_path,
    errors_only=False
):
    with open(output_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "indice_test",
            "indice_original_dataset",
            "etiqueta_real",
            "caracter_real",
            "etiqueta_predicha",
            "caracter_predicho",
            "direccion_eprom_real",
            "direccion_eprom_predicha",
            "distancia_minima",
            "empate",
            "cantidad_ganadores",
            "confianza",
            "correcto"
        ])

        for i in range(len(y_test)):
            real = int(y_test[i])
            predicted = int(predictions[i])
            correct = predicted == real

            if errors_only and correct:
                continue

            writer.writerow([
                i,
                int(original_indices[i]),
                real,
                class_names[real],
                predicted,
                class_names[predicted],
                int(address_test[i]),
                int(address_map[predicted]),
                int(distance_test[i]),
                bool(tie_test[i]),
                int(winners_test[i]),
                float(confidence[i]),
                bool(correct)
            ])


# ============================================================
# EVALUACION PRINCIPAL
# ============================================================

def main():
    start_time = time.perf_counter()

    print("=" * 76)
    print("B3.4 - EVALUACION FINAL CNN EMULADORA V1")
    print("=" * 76)
    print("Modelo:", MODEL_PATH)
    print("Split:", SPLIT_PATH)
    print("IMPORTANTE: no se ejecutara model.fit ni se modificaran los pesos.")

    for path in (SPLIT_PATH, MODEL_PATH, MAPPING_PATH):
        if not path.exists():
            raise FileNotFoundError(f"No se encontro el archivo requerido: {path}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    class_names, address_map = load_class_mapping()

    if SPLIT_META_PATH.exists():
        with open(SPLIT_META_PATH, "r", encoding="utf-8") as f:
            split_metadata = json.load(f)
        expected_from_metadata = int(
            split_metadata.get("cantidades", {}).get(
                "prueba_reservada", EXPECTED_TEST_SAMPLES
            )
        )
    else:
        split_metadata = None
        expected_from_metadata = EXPECTED_TEST_SAMPLES

    required_arrays = {
        "X_test",
        "y_test",
        "direccion_test",
        "distancia_test",
        "empate_test",
        "ganadores_test",
        "indices_test",
    }

    with np.load(SPLIT_PATH, allow_pickle=False) as data:
        missing = sorted(required_arrays.difference(data.files))
        if missing:
            raise ValueError(
                f"Faltan arrays en el split reservado: {missing}"
            )

        X_test = data["X_test"]
        y_test = data["y_test"].astype(np.int64)
        address_test = data["direccion_test"].astype(np.uint16)
        distance_test = data["distancia_test"]
        tie_test = data["empate_test"].astype(bool)
        winners_test = data["ganadores_test"]
        original_indices = data["indices_test"].astype(np.int64)

    n = len(y_test)

    if X_test.shape != (n, 8, 8, 1):
        raise ValueError(f"Forma incorrecta de X_test: {X_test.shape}")
    if n != expected_from_metadata:
        raise ValueError(
            f"El split indica {expected_from_metadata} muestras de prueba, "
            f"pero X_test contiene {n}."
        )
    if n != EXPECTED_TEST_SAMPLES:
        raise ValueError(
            f"Se esperaban {EXPECTED_TEST_SAMPLES} muestras de prueba y hay {n}."
        )

    arrays_aux = (
        address_test,
        distance_test,
        tie_test,
        winners_test,
        original_indices
    )
    if any(len(array) != n for array in arrays_aux):
        raise ValueError("Los arrays auxiliares no coinciden en longitud.")

    if not np.isin(X_test, [0, 1]).all():
        raise ValueError("X_test contiene valores distintos de 0 y 1.")
    if not np.isin(y_test, CLASS_IDS).all():
        raise ValueError("y_test contiene etiquetas fuera del rango 0..35.")
    if not np.array_equal(np.unique(y_test), CLASS_IDS):
        raise ValueError("El conjunto de prueba no contiene las 36 clases.")
    if np.any(winners_test < 1):
        raise ValueError("Hay muestras con cero ganadores.")
    if not np.array_equal(tie_test, winners_test > 1):
        raise ValueError(
            "El indicador de empate no coincide con cantidad_ganadores."
        )
    if not np.array_equal(address_map[y_test], address_test):
        raise ValueError(
            "Hay diferencias entre las etiquetas y sus direcciones EPROM reales."
        )

    print("\nConjunto de prueba cargado:")
    print("  Muestras:", f"{n:,}")
    print("  Forma X_test:", X_test.shape)
    print("  Clases:", len(np.unique(y_test)))
    print("  Empates:", f"{int(tie_test.sum()):,}",
          f"({tie_test.mean() * 100:.3f}%)")
    print("  Sin empate:", f"{int((~tie_test).sum()):,}",
          f"({(~tie_test).mean() * 100:.3f}%)")

    # Cargar el modelo ya entrenado. compile=False evita compilarlo de nuevo.
    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    if tuple(model.input_shape[1:]) != (8, 8, 1):
        raise ValueError(
            f"Entrada inesperada del modelo: {model.input_shape}"
        )
    if int(model.output_shape[-1]) != NUM_CLASSES:
        raise ValueError(
            f"El modelo no tiene 36 salidas: {model.output_shape}"
        )

    print("\nModelo cargado. Generando predicciones...")
    probabilities = model.predict(
        X_test.astype(np.float32),
        batch_size=BATCH_SIZE,
        verbose=1
    )

    if probabilities.shape != (n, NUM_CLASSES):
        raise ValueError(
            f"Salida inesperada de la CNN: {probabilities.shape}"
        )

    predictions = np.argmax(probabilities, axis=1).astype(np.int64)
    confidence = np.max(probabilities, axis=1)

    correct = predictions == y_test
    tie_mask = tie_test
    no_tie_mask = ~tie_mask

    predicted_addresses = address_map[predictions]

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_IDS,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    metrics = {
        "etapa": "B3.4 - Evaluacion final",
        "modelo": str(MODEL_PATH),
        "split": str(SPLIT_PATH),
        "muestras_prueba": int(n),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "accuracy_direccion_eprom": float(
            np.mean(predicted_addresses == address_test)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "macro_precision": float(
            precision_score(
                y_test, predictions, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_test, predictions, average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_test, predictions, average="macro", zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_test, predictions, average="weighted", zero_division=0
            )
        ),
        "accuracy_con_empate": (
            float(np.mean(correct[tie_mask]))
            if np.any(tie_mask) else None
        ),
        "muestras_con_empate": int(tie_mask.sum()),
        "accuracy_sin_empate": (
            float(np.mean(correct[no_tie_mask]))
            if np.any(no_tie_mask) else None
        ),
        "muestras_sin_empate": int(no_tie_mask.sum()),
        "errores_totales": int((~correct).sum()),
        "porcentaje_errores": float((~correct).mean() * 100),
        "confianza_media": float(confidence.mean()),
        "regla_etiquetado_empates": (
            "Se conserva la etiqueta de referencia del dataset, "
            "resuelta por la menor direccion fisica EPROM."
        ),
        "conjunto_prueba_usado_para_entrenamiento": False,
        "conjunto_prueba_usado_para_seleccion": False,
    }

    cm = confusion_matrix(y_test, predictions, labels=CLASS_IDS)

    # Guardar resultados numéricos.
    summary_path = RESULT_DIR / "resumen_evaluacion_final_v1.json"
    class_report_path = RESULT_DIR / "reporte_por_clase_v1.csv"
    confusion_csv_path = RESULT_DIR / "matriz_confusion_v1.csv"
    predictions_path = RESULT_DIR / "predicciones_prueba_v1.csv"
    errors_path = RESULT_DIR / "errores_prueba_v1.csv"
    confusion_png_path = RESULT_DIR / "matriz_confusion_v1.png"
    confusion_norm_png_path = (
        RESULT_DIR / "matriz_confusion_normalizada_v1.png"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metricas": metrics,
                "reporte_por_clase": report,
                "metadatos_split": split_metadata,
            },
            f,
            ensure_ascii=False,
            indent=4
        )

    save_class_report(
        report, class_names, address_map, class_report_path
    )
    save_confusion_csv(cm, class_names, confusion_csv_path)

    save_predictions(
        predictions,
        confidence,
        y_test,
        address_test,
        distance_test,
        tie_test,
        winners_test,
        original_indices,
        class_names,
        address_map,
        predictions_path,
        errors_only=False
    )

    save_predictions(
        predictions,
        confidence,
        y_test,
        address_test,
        distance_test,
        tie_test,
        winners_test,
        original_indices,
        class_names,
        address_map,
        errors_path,
        errors_only=True
    )

    save_confusion_plot(
        cm, class_names, confusion_png_path, normalized=False
    )
    save_confusion_plot(
        cm, class_names, confusion_norm_png_path, normalized=True
    )

    elapsed = time.perf_counter() - start_time
    metrics["tiempo_evaluacion_segundos"] = float(elapsed)

    # Actualizar el resumen con el tiempo total.
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metricas": metrics,
                "reporte_por_clase": report,
                "metadatos_split": split_metadata,
            },
            f,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 76)
    print("RESULTADOS FINALES - CONJUNTO DE PRUEBA")
    print("=" * 76)
    for key in (
        "accuracy",
        "accuracy_direccion_eprom",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "accuracy_con_empate",
        "accuracy_sin_empate",
    ):
        value = metrics[key]
        if value is not None:
            print(f"{key}: {value:.6f} ({value * 100:.2f}%)")
        else:
            print(f"{key}: N/A")

    print("Muestras con empate:", metrics["muestras_con_empate"])
    print("Muestras sin empate:", metrics["muestras_sin_empate"])
    print("Errores:", metrics["errores_totales"])
    print("Tiempo:", f"{elapsed:.2f} s")

    print("\nArchivos generados:")
    for path in (
        summary_path,
        class_report_path,
        confusion_csv_path,
        confusion_png_path,
        confusion_norm_png_path,
        predictions_path,
        errors_path,
    ):
        print(" -", path)

    print("\nEVALUACION COMPLETADA. EL MODELO NO FUE ENTRENADO NI MODIFICADO.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
