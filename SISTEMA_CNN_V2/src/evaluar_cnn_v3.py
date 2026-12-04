
import json
import csv
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


# ============================================================
# CONFIGURACION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_DATASET = (
    BASE_DIR / "datos/reconocimiento/v3/"
    "dataset_reconocimiento_v3.npz"
)

RUTA_MEMORIA = BASE_DIR / "memoria/patrones.json"

RUTA_MODELOS = BASE_DIR / "modelos/v3"

RUTA_SALIDA = (
    BASE_DIR / "resultados/reconocimiento/v3/etapa9"
)

CLASES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

MODELOS = {
    "COMPACTA": RUTA_MODELOS / "cnn_compacta_v3.keras",
    "PROFUNDA": RUTA_MODELOS / "cnn_profunda_v3.keras"
}

# Primero se comprueban los desplazamientos de dos casillas.
DESPLAZAMIENTOS = {
    "2_casillas_rectas": [
        (2, 0), (-2, 0), (0, 2), (0, -2)
    ],

    "2_casillas_diagonales": [
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ],

    "1_casilla": [
        (1, 0), (-1, 0), (0, 1), (0, -1)
    ]
}


# ============================================================
# CARGAR DATASET
# ============================================================

def cargar_dataset():

    if not RUTA_DATASET.exists():
        raise FileNotFoundError(RUTA_DATASET)

    datos = np.load(RUTA_DATASET)

    X_train = datos["X_train"]
    X_val = datos["X_val"]
    X_test = datos["X_test"]

    y_test = datos["y_test"].astype(np.int64)

    X_test = X_test.astype(np.float32)

    assert X_test.shape[1:] == (8, 8, 1)
    assert len(X_test) == len(y_test)

    assert y_test.min() >= 0
    assert y_test.max() < 36

    print("\nDATASET CARGADO")
    print("Entrenamiento:", X_train.shape)
    print("Validacion:", X_val.shape)
    print("Prueba:", X_test.shape)

    return X_train, X_val, X_test, y_test


# ============================================================
# CALCULAR METRICAS
# ============================================================

def calcular_metricas(y_real, y_pred, probabilidades):

    matriz = np.zeros((36, 36), dtype=np.int64)

    np.add.at(matriz, (y_real, y_pred), 1)

    resultados = []

    for i in range(36):

        tp = int(matriz[i, i])

        soporte = int(matriz[i].sum())

        predichos = int(matriz[:, i].sum())

        precision = tp / predichos if predichos else 0

        recall = tp / soporte if soporte else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        resultados.append({
            "clase": CLASES[i],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "soporte": soporte
        })

    accuracy = float(np.mean(y_real == y_pred))

    macro_precision = np.mean(
        [r["precision"] for r in resultados]
    )

    macro_recall = np.mean(
        [r["recall"] for r in resultados]
    )

    macro_f1 = np.mean(
        [r["f1"] for r in resultados]
    )

    weighted_f1 = sum(
        r["f1"] * r["soporte"] for r in resultados
    ) / len(y_real)

    probabilidades_correctas = probabilidades[
        np.arange(len(y_real)), y_real
    ]

    loss = float(
        -np.mean(
            np.log(np.clip(probabilidades_correctas, 1e-7, 1))
        )
    )

    return {
        "accuracy": float(accuracy),
        "loss": loss,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "matriz_confusion": matriz,
        "por_clase": resultados
    }


# ============================================================
# GUARDAR MATRIZ DE CONFUSION
# ============================================================

def guardar_matriz_confusion(matriz, nombre):

    suma_filas = matriz.sum(axis=1, keepdims=True)

    normalizada = np.divide(
        matriz,
        suma_filas,
        out=np.zeros_like(matriz, dtype=float),
        where=suma_filas != 0
    )

    fig, ax = plt.subplots(figsize=(15, 13))

    imagen = ax.imshow(
        normalizada,
        interpolation="nearest",
        vmin=0,
        vmax=1,
        cmap="Blues"
    )

    fig.colorbar(imagen, ax=ax, label="Proporcion")

    ax.set_xticks(range(36))
    ax.set_yticks(range(36))

    ax.set_xticklabels(CLASSES := CLASES, rotation=90)
    ax.set_yticklabels(CLASSES)

    ax.set_xlabel("Caracter predicho")
    ax.set_ylabel("Caracter real")

    ax.set_title(
        "Matriz de confusion normalizada - " + nombre
    )

    fig.tight_layout()

    ruta = RUTA_SALIDA / (
        "matriz_confusion_" + nombre.lower() + ".png"
    )

    fig.savefig(ruta, dpi=180, bbox_inches="tight")

    plt.close(fig)

    print("Matriz guardada:", ruta)


# ============================================================
# GUARDAR RESULTADOS POR CLASE
# ============================================================

def guardar_metricas_clase(metricas, nombre):

    ruta = RUTA_SALIDA / (
        "metricas_clase_" + nombre.lower() + ".csv"
    )

    with open(ruta, "w", newline="", encoding="utf-8-sig") as f:

        campos = [
            "clase", "precision", "recall", "f1", "soporte"
        ]

        escritor = csv.DictWriter(f, fieldnames=campos)

        escritor.writeheader()

        escritor.writerows(metricas["por_clase"])

    return ruta


# ============================================================
# EVALUAR MODELO CON EL CONJUNTO DE PRUEBA
# ============================================================

def evaluar_modelo(modelo, X_test, y_test, nombre):

    print("\n" + "=" * 65)
    print("EVALUANDO CNN:", nombre)
    print("=" * 65)

    # Calentamiento para no incluir la primera ejecucion
    # en la medicion de velocidad.

    modelo.predict(
        X_test[:min(32, len(X_test))],
        verbose=0
    )

    inicio = time.perf_counter()

    probabilidades = modelo.predict(
        X_test,
        batch_size=32,
        verbose=0
    )

    tiempo = time.perf_counter() - inicio

    predicciones = np.argmax(
        probabilidades, axis=1
    )

    metricas = calcular_metricas(
        y_test,
        predicciones,
        probabilidades
    )

    metricas["tiempo_inferencia"] = float(tiempo)

    metricas["ms_por_muestra"] = float(
        tiempo * 1000 / len(X_test)
    )

    print("Muestras evaluadas:", len(X_test))

    print(
        "Accuracy:",
        f"{metricas['accuracy'] * 100:.4f}%"
    )

    print(
        "Macro F1:",
        f"{metricas['macro_f1'] * 100:.4f}%"
    )

    print("Loss:", round(metricas["loss"], 6))

    print(
        "Tiempo de inferencia:",
        round(tiempo, 5), "segundos"
    )

    guardar_matriz_confusion(
        metricas["matriz_confusion"], nombre
    )

    guardar_metricas_clase(metricas, nombre)

    ruta_csv = RUTA_SALIDA / (
        "predicciones_" + nombre.lower() + ".csv"
    )

    with open(ruta_csv, "w", newline="", encoding="utf-8-sig") as f:

        escritor = csv.writer(f)

        escritor.writerow([
            "Muestra",
            "Caracter_real",
            "Caracter_predicho",
            "Correcto",
            "Confianza"
        ])

        for i in range(len(y_test)):

            escritor.writerow([
                i,
                CLASES[y_test[i]],
                CLASES[predicciones[i]],
                y_test[i] == predicciones[i],
                float(np.max(probabilidades[i]))
            ])

    return metricas, probabilidades


# ============================================================
# DESPLAZAR MATRIZ SIN RECORTAR PIXELES
# ============================================================

def desplazar_matriz(matriz, dx, dy):

    coordenadas = np.argwhere(matriz == 1)

    if len(coordenadas) == 0:
        return None

    nuevas_y = coordenadas[:, 0] + dy
    nuevas_x = coordenadas[:, 1] + dx

    # No permitir perdida de pixeles.

    if (
        np.any(nuevas_y < 0)
        or np.any(nuevas_y > 7)
        or np.any(nuevas_x < 0)
        or np.any(nuevas_x > 7)
    ):
        return None

    resultado = np.zeros((8, 8), dtype=np.uint8)

    resultado[nuevas_y, nuevas_x] = 1

    return resultado


# ============================================================
# GENERAR DESPLAZAMIENTOS NUEVOS
# ============================================================

def generar_pruebas_desplazamiento(
    X_train, X_val, X_test
):

    with open(RUTA_MEMORIA, "r", encoding="utf-8") as f:
        memoria = json.load(f)

    patrones = memoria["patrones"]

    # Todas estas matrices ya fueron vistas por el proceso
    # de entrenamiento, validacion o prueba: no se reutilizan.

    conocidas = set()

    for conjunto in (X_train, X_val, X_test):

        for muestra in conjunto:

            conocidas.add(
                np.asarray(muestra).reshape(8, 8).tobytes()
            )

    registros = defaultdict(list)

    etiquetas_por_matriz = defaultdict(set)

    for patron in patrones:

        original = np.asarray(
            patron["matriz"], dtype=np.uint8
        )

        etiqueta = int(patron["etiqueta"])

        caracter = str(patron["caracter"])

        for grupo, desplazamientos in DESPLAZAMIENTOS.items():

            for dx, dy in desplazamientos:

                nueva = desplazar_matriz(
                    original, dx, dy
                )

                if nueva is None:
                    continue

                clave = nueva.tobytes()

                # Evitar matrices ya presentes en los conjuntos.

                if clave in conocidas:
                    continue

                etiquetas_por_matriz[clave].add(etiqueta)

                registros[clave].append({
                    "grupo": grupo,
                    "etiqueta": etiqueta,
                    "caracter": caracter,
                    "dx": dx,
                    "dy": dy,
                    "matriz": nueva
                })

    grupos_finales = defaultdict(list)

    ambiguas = 0

    for clave, candidatos in registros.items():

        # Descartar matrices que puedan representar
        # dos caracteres diferentes.

        if len(etiquetas_por_matriz[clave]) > 1:
            ambiguas += 1
            continue

        # Evitar contar dos veces la misma matriz.

        grupos_finales[
            candidatos[0]["grupo"]
        ].append(candidatos[0])

    print("\nPRUEBAS DE DESPLAZAMIENTO")

    for grupo in DESPLAZAMIENTOS:

        print(
            grupo + ":",
            len(grupos_finales[grupo]),
            "muestras nuevas"
        )

    print("Matrices ambiguas descartadas:", ambiguas)

    return grupos_finales


# ============================================================
# EVALUAR ROBUSTEZ ANTE DESPLAZAMIENTOS
# ============================================================

def evaluar_desplazamientos(modelo, grupos, nombre):

    resultados = {}

    registros_csv = []

    for grupo, muestras in grupos.items():

        if not muestras:
            resultados[grupo] = None
            continue

        X = np.asarray(
            [m["matriz"] for m in muestras],
            dtype=np.float32
        ).reshape(-1, 8, 8, 1)

        y = np.asarray(
            [m["etiqueta"] for m in muestras],
            dtype=np.int64
        )

        probabilidades = modelo.predict(
            X,
            batch_size=32,
            verbose=0
        )

        predicciones = np.argmax(
            probabilidades, axis=1
        )

        accuracy = float(
            np.mean(predicciones == y)
        )

        resultados[grupo] = {
            "muestras": len(y),
            "accuracy": accuracy
        }

        for i, muestra in enumerate(muestras):

            registros_csv.append([
                nombre,
                grupo,
                muestra["caracter"],
                muestra["dx"],
                muestra["dy"],
                CLASES[y[i]],
                CLASES[predicciones[i]],
                y[i] == predicciones[i],
                float(np.max(probabilidades[i]))
            ])

        print(
            nombre,
            "|",
            grupo,
            "|",
            f"{accuracy * 100:.2f}%",
            "|",
            len(y),
            "muestras"
        )

    return resultados, registros_csv


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    inicio = time.perf_counter()

    print("=" * 70)
    print("ETAPA 9 - EVALUACION FINAL CNN V3")
    print("=" * 70)

    RUTA_SALIDA.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_test = cargar_dataset()

    modelos_cargados = {}

    resumen = {}

    # --------------------------------------------------------
    # EVALUAR AMBAS ARQUITECTURAS
    # --------------------------------------------------------

    for nombre, ruta in MODELOS.items():

        if not ruta.exists():
            raise FileNotFoundError(ruta)

        print("\nCargando:", nombre)

        modelo = tf.keras.models.load_model(
            ruta,
            compile=False
        )

        modelos_cargados[nombre] = modelo

        metricas, _ = evaluar_modelo(
            modelo,
            X_test,
            y_test,
            nombre
        )

        resumen[nombre] = {
            k: v
            for k, v in metricas.items()
            if k not in ("matriz_confusion", "por_clase")
        }

    # --------------------------------------------------------
    # PRUEBAS DE DESPLAZAMIENTO
    # --------------------------------------------------------

    grupos = generar_pruebas_desplazamiento(
        X_train, X_val, X_test
    )

    resumen_desplazamientos = {}

    todas_las_filas = []

    for nombre, modelo in modelos_cargados.items():

        resultados, filas = evaluar_desplazamientos(
            modelo, grupos, nombre
        )

        resumen_desplazamientos[nombre] = resultados

        todas_las_filas.extend(filas)

    # --------------------------------------------------------
    # GUARDAR RESULTADOS DE DESPLAZAMIENTOS
    # --------------------------------------------------------

    ruta_csv = RUTA_SALIDA / "pruebas_desplazamiento.csv"

    with open(ruta_csv, "w", newline="", encoding="utf-8-sig") as f:

        escritor = csv.writer(f)

        escritor.writerow([
            "Modelo",
            "Grupo",
            "Caracter",
            "dx",
            "dy",
            "Real",
            "Predicho",
            "Correcto",
            "Confianza"
        ])

        escritor.writerows(todas_las_filas)

    # --------------------------------------------------------
    # RESUMEN FINAL
    # --------------------------------------------------------

    informe = {
        "etapa": 9,
        "version": "CNN V3",
        "muestras_prueba": int(len(X_test)),
        "resultados_modelos": resumen,
        "pruebas_desplazamiento": resumen_desplazamientos,
        "tiempo_total": float(
            time.perf_counter() - inicio
        )
    }

    ruta_json = RUTA_SALIDA / "evaluacion_final_v3.json"

    with open(ruta_json, "w", encoding="utf-8") as f:

        json.dump(
            informe,
            f,
            ensure_ascii=False,
            indent=4
        )

    # --------------------------------------------------------
    # COMPARACION
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("COMPARACION FINAL")
    print("=" * 70)

    for nombre, datos in resumen.items():

        print(
            nombre,
            "| Accuracy:",
            f"{datos['accuracy'] * 100:.4f}%",
            "| Macro F1:",
            f"{datos['macro_f1'] * 100:.4f}%",
            "| Loss:",
            round(datos["loss"], 6)
        )

    print("\nInforme guardado:", ruta_json)

    print("Resultados:", RUTA_SALIDA)

    print("\nETAPA 9 - EVALUACION COMPLETADA")

    print(
        "Tiempo total:",
        round(informe["tiempo_total"], 2),
        "segundos"
    )


if __name__ == "__main__":
    main()
