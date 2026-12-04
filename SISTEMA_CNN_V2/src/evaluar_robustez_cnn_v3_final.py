"""
ETAPA 10 - EVALUACION FINAL DE ROBUSTEZ CNN V3

Evaluacion de estres sin entrenamiento:
- Usa exclusivamente muestras reservadas de X_test como bases.
- Aplica transformaciones nuevas y excluye toda matriz presente en train/val/test.
- Descarta matrices ambiguas entre clases y duplicados entre grupos.
- Evalua las mismas matrices con CNN compacta y profunda.
- Guarda las matrices completas, predicciones, metricas, graficas y hashes.

No modifica modelos, dataset ni resultados anteriores.
"""

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


# ============================================================
# CONFIGURACION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_DATASET = (
    BASE_DIR / "datos" / "reconocimiento" / "v3"
    / "dataset_reconocimiento_v3.npz"
)
RUTA_METADATOS = (
    BASE_DIR / "datos" / "reconocimiento" / "v3"
    / "metadatos_dataset_v3.json"
)
RUTA_MEMORIA = BASE_DIR / "memoria" / "patrones.json"
RUTA_MODELOS = BASE_DIR / "modelos" / "v3"

RUTA_SALIDA = (
    BASE_DIR / "resultados" / "reconocimiento" / "v3"
    / "etapa10_robustez_final"
)

MODELOS = {
    "COMPACTA": RUTA_MODELOS / "cnn_compacta_v3.keras",
    "PROFUNDA": RUTA_MODELOS / "cnn_profunda_v3.keras",
}

CLASES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SEMILLA = 20261204

MUESTRAS_OBJETIVO_POR_CLASE = 12
CANDIDATOS_POR_CLASE = 24
INTENTOS_MAXIMOS_POR_CLASE = 1200
BATCH_SIZE = 64

# Los desplazamientos son relativos a muestras reservadas de X_test.
DESPLAZAMIENTOS = {
    "desplazamiento_1_recto": [
        (1, 0), (-1, 0), (0, 1), (0, -1)
    ],
    "desplazamiento_1_diagonal": [
        (1, 1), (1, -1), (-1, 1), (-1, -1)
    ],
    "desplazamiento_2_recto": [
        (2, 0), (-2, 0), (0, 2), (0, -2)
    ],
    "desplazamiento_2_diagonal": [
        (2, 2), (2, -2), (-2, 2), (-2, -2)
    ],
}

ORDEN_GRUPOS = [
    "desplazamiento_1_recto",
    "desplazamiento_1_diagonal",
    "desplazamiento_2_recto",
    "desplazamiento_2_diagonal",
    "alteracion_1_pixel",
    "alteracion_2_pixel",
    "alteracion_3_pixel",
    "segmento_eliminado_2_pixeles",
    "segmento_eliminado_3_pixeles",
    "desplazamiento_1_mas_1_pixel",
    "desplazamiento_2_mas_1_pixel",
]


# ============================================================
# UTILIDADES
# ============================================================

def sha256_archivo(ruta):
    hash_obj = hashlib.sha256()
    with open(ruta, "rb") as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b""):
            hash_obj.update(bloque)
    return hash_obj.hexdigest()


def matriz_a_bits(matriz):
    return "".join(str(int(v)) for v in np.asarray(matriz).reshape(-1))


def matriz_a_filas(matriz):
    return ["".join(str(int(v)) for v in fila) for fila in matriz]


def contar_componentes(matriz):
    visitados = np.zeros((8, 8), dtype=bool)
    total = 0

    for y in range(8):
        for x in range(8):
            if matriz[y, x] == 0 or visitados[y, x]:
                continue

            total += 1
            pila = [(y, x)]
            visitados[y, x] = True

            while pila:
                cy, cx = pila.pop()
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        ny, nx = cy + dy, cx + dx
                        if (
                            0 <= ny < 8 and 0 <= nx < 8
                            and matriz[ny, nx] == 1
                            and not visitados[ny, nx]
                        ):
                            visitados[ny, nx] = True
                            pila.append((ny, nx))
    return total


def contar_vecinos(matriz, y, x):
    total = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < 8 and 0 <= nx < 8:
                total += int(matriz[ny, nx])
    return total


def desplazar_sin_recortar(matriz, dx, dy):
    coordenadas = np.argwhere(matriz == 1)
    if len(coordenadas) == 0:
        return None

    nuevas_y = coordenadas[:, 0] + dy
    nuevas_x = coordenadas[:, 1] + dx

    if (
        np.any(nuevas_y < 0) or np.any(nuevas_y > 7)
        or np.any(nuevas_x < 0) or np.any(nuevas_x > 7)
    ):
        return None

    resultado = np.zeros((8, 8), dtype=np.uint8)
    resultado[nuevas_y, nuevas_x] = 1

    if int(resultado.sum()) != int(matriz.sum()):
        raise RuntimeError("El desplazamiento altero la cantidad de pixeles.")
    return resultado


# ============================================================
# CARGA Y VALIDACION DE FUENTES
# ============================================================

def cargar_fuentes():
    for ruta in (RUTA_DATASET, RUTA_MEMORIA, *MODELOS.values()):
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontro: {ruta}")

    datos = np.load(RUTA_DATASET)

    X_train = datos["X_train"]
    y_train = datos["y_train"].astype(np.int64)
    X_val = datos["X_val"]
    y_val = datos["y_val"].astype(np.int64)
    X_test = datos["X_test"]
    y_test = datos["y_test"].astype(np.int64)

    for nombre, X, y in (
        ("entrenamiento", X_train, y_train),
        ("validacion", X_val, y_val),
        ("prueba", X_test, y_test),
    ):
        if X.ndim != 4 or X.shape[1:] != (8, 8, 1):
            raise ValueError(f"Forma incorrecta en {nombre}: {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"Cantidad de etiquetas incorrecta en {nombre}.")
        if not np.isin(X, [0, 1]).all():
            raise ValueError(f"Se encontraron valores no binarios en {nombre}.")
        if len(y) == 0 or y.min() < 0 or y.max() >= 36:
            raise ValueError(f"Etiquetas invalidas en {nombre}.")
        if len(np.unique(y)) != 36:
            raise ValueError(f"No estan presentes las 36 clases en {nombre}.")

    with open(RUTA_MEMORIA, "r", encoding="utf-8") as archivo:
        memoria = json.load(archivo)

    patrones = sorted(
        memoria.get("patrones", []),
        key=lambda p: int(p["etiqueta"])
    )
    if len(patrones) != 36:
        raise ValueError("Se esperaban exactamente 36 patrones EPROM.")

    patrones_por_clase = {}
    for clase, patron in enumerate(patrones):
        if int(patron["etiqueta"]) != clase:
            raise ValueError("Las etiquetas de memoria deben ir de 0 a 35.")

        matriz = np.asarray(patron["matriz"], dtype=np.uint8)
        if matriz.shape != (8, 8) or not np.isin(matriz, [0, 1]).all():
            raise ValueError(f"Matriz EPROM invalida para {patron['caracter']}.")

        patrones_por_clase[clase] = {
            "caracter": str(patron["caracter"]),
            "direccion": int(patron.get("direccion_real", -1)),
            "matriz": matriz,
        }

    conocidas = set()
    for X in (X_train, X_val, X_test):
        for muestra in X:
            conocidas.add(
                np.asarray(muestra).reshape(8, 8).astype(np.uint8).tobytes()
            )

    bases_por_clase = defaultdict(list)
    for indice, (muestra, etiqueta) in enumerate(zip(X_test, y_test)):
        matriz = np.asarray(muestra).reshape(8, 8).astype(np.uint8)
        if int(matriz.sum()) >= 2:
            bases_por_clase[int(etiqueta)].append((indice, matriz))

    for clase in range(36):
        if len(bases_por_clase[clase]) < 5:
            raise ValueError(
                f"La clase {CLASES[clase]} tiene menos de 5 bases en X_test."
            )

    metadatos = {}
    if RUTA_METADATOS.exists():
        with open(RUTA_METADATOS, "r", encoding="utf-8") as archivo:
            metadatos = json.load(archivo)

    print("\nFUENTES VALIDADAS")
    print("Train:", X_train.shape, "| Val:", X_val.shape, "| Test:", X_test.shape)
    print("Clases:", len(patrones_por_clase))
    print("Matrices distintas presentes en los tres conjuntos:", len(conocidas))
    print("Las matrices generadas se derivaran exclusivamente de X_test.")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "patrones": patrones_por_clase,
        "conocidas": conocidas,
        "bases_por_clase": bases_por_clase,
        "metadatos": metadatos,
    }


# ============================================================
# TRANSFORMACIONES CONTROLADAS
# ============================================================

def alterar_pixeles(matriz_base, cantidad, rng):
    """
    Cambia exactamente 'cantidad' posiciones distintas.
    Cada cambio debe conservar el numero de componentes conectados.
    Puede agregar o eliminar pixeles, sin revertir cambios previos.
    """
    actual = matriz_base.copy()
    componentes_base = contar_componentes(matriz_base)
    posiciones_cambiadas = set()

    for _ in range(cantidad):
        coordenadas = rng.permutation(64)
        elegido = None

        for indice in coordenadas:
            y, x = divmod(int(indice), 8)
            if (y, x) in posiciones_cambiadas:
                continue

            prueba = actual.copy()

            if actual[y, x] == 0:
                if contar_vecinos(actual, y, x) < 1:
                    continue
                prueba[y, x] = 1
            else:
                if contar_vecinos(actual, y, x) < 2:
                    continue
                prueba[y, x] = 0
                if int(prueba.sum()) < 2:
                    continue

            if contar_componentes(prueba) == componentes_base:
                elegido = (y, x, prueba)
                break

        if elegido is None:
            return None

        y, x, actual = elegido
        posiciones_cambiadas.add((y, x))

    if int(np.count_nonzero(actual != matriz_base)) != cantidad:
        return None
    return actual


def eliminar_segmento(matriz_base, cantidad, rng):
    """Elimina 2 o 3 pixeles conectados y conserva conectividad global."""
    coordenadas = [tuple(map(int, p)) for p in np.argwhere(matriz_base == 1)]
    if len(coordenadas) <= cantidad + 1:
        return None

    componentes_base = contar_componentes(matriz_base)

    for _ in range(50):
        inicio = coordenadas[int(rng.integers(0, len(coordenadas)))]
        segmento = [inicio]

        while len(segmento) < cantidad:
            frontera = set()
            for y, x in segmento:
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        punto = (ny, nx)
                        if (
                            0 <= ny < 8 and 0 <= nx < 8
                            and matriz_base[ny, nx] == 1
                            and punto not in segmento
                        ):
                            frontera.add(punto)

            if not frontera:
                break

            opciones = list(frontera)
            siguiente = opciones[int(rng.integers(0, len(opciones)))]
            segmento.append(siguiente)

        if len(segmento) != cantidad:
            continue

        resultado = matriz_base.copy()
        for y, x in segmento:
            resultado[y, x] = 0

        if (
            int(resultado.sum()) >= 2
            and contar_componentes(resultado) == componentes_base
        ):
            return resultado

    return None


# ============================================================
# GENERACION DE CANDIDATOS A PARTIR DE X_TEST
# ============================================================

def transformacion(grupo, base, rng):
    dx = 0
    dy = 0
    modificados = 0

    if grupo in DESPLAZAMIENTOS:
        dx, dy = DESPLAZAMIENTOS[grupo][
            int(rng.integers(0, len(DESPLAZAMIENTOS[grupo])))
        ]
        resultado = desplazar_sin_recortar(base, dx, dy)
        return None if resultado is None else (resultado, dx, dy, 0)

    if grupo.startswith("alteracion_"):
        cantidad = int(grupo.split("_")[1])
        resultado = alterar_pixeles(base, cantidad, rng)
        return None if resultado is None else (resultado, 0, 0, cantidad)

    if grupo.startswith("segmento_eliminado_"):
        cantidad = int(grupo.split("_")[2])
        resultado = eliminar_segmento(base, cantidad, rng)
        return None if resultado is None else (resultado, 0, 0, cantidad)

    if grupo == "desplazamiento_1_mas_1_pixel":
        opciones = (
            DESPLAZAMIENTOS["desplazamiento_1_recto"]
            + DESPLAZAMIENTOS["desplazamiento_1_diagonal"]
        )
        dx, dy = opciones[int(rng.integers(0, len(opciones)))]
        desplazada = desplazar_sin_recortar(base, dx, dy)
        if desplazada is None:
            return None
        resultado = alterar_pixeles(desplazada, 1, rng)
        return None if resultado is None else (resultado, dx, dy, 1)

    if grupo == "desplazamiento_2_mas_1_pixel":
        opciones = (
            DESPLAZAMIENTOS["desplazamiento_2_recto"]
            + DESPLAZAMIENTOS["desplazamiento_2_diagonal"]
        )
        dx, dy = opciones[int(rng.integers(0, len(opciones)))]
        desplazada = desplazar_sin_recortar(base, dx, dy)
        if desplazada is None:
            return None
        resultado = alterar_pixeles(desplazada, 1, rng)
        return None if resultado is None else (resultado, dx, dy, 1)

    raise ValueError(f"Grupo de transformacion desconocido: {grupo}")


def generar_banco_candidatos(fuentes):
    conocidos = fuentes["conocidas"]
    bases = fuentes["bases_por_clase"]
    patrones = fuentes["patrones"]

    candidatos = []
    intentos_rechazados_dataset = 0
    intentos_por_grupo = {}

    for indice_grupo, grupo in enumerate(ORDEN_GRUPOS):
        print(f"\nGenerando: {grupo}")
        total_grupo = 0

        for clase in range(36):
            rng = np.random.default_rng(
                SEMILLA + indice_grupo * 100003 + clase * 1009
            )
            bases_clase = bases[clase]
            pool_clase = {}
            intentos = 0

            while (
                len(pool_clase) < CANDIDATOS_POR_CLASE
                and intentos < INTENTOS_MAXIMOS_POR_CLASE
            ):
                intentos += 1
                base_indice, base = bases_clase[
                    int(rng.integers(0, len(bases_clase)))
                ]

                salida = transformacion(grupo, base, rng)
                if salida is None:
                    continue

                nueva, dx, dy, modificados = salida
                if int(nueva.sum()) < 2:
                    continue

                clave = nueva.tobytes()
                if clave in conocidos:
                    intentos_rechazados_dataset += 1
                    continue
                if clave in pool_clase:
                    continue

                pool_clase[clave] = {
                    "grupo": grupo,
                    "etiqueta": clase,
                    "caracter": patrones[clase]["caracter"],
                    "direccion": patrones[clase]["direccion"],
                    "base_test_indice": int(base_indice),
                    "dx": int(dx),
                    "dy": int(dy),
                    "pixeles_extra_modificados": int(modificados),
                    "base": base.copy(),
                    "matriz": nueva.copy(),
                }

            candidatos.extend(pool_clase.values())
            total_grupo += len(pool_clase)

        intentos_por_grupo[grupo] = total_grupo
        print(
            f"  Candidatos unicos fuera del dataset: {total_grupo} "
            f"(objetivo de pool: {36 * CANDIDATOS_POR_CLASE})"
        )

    return candidatos, intentos_rechazados_dataset, intentos_por_grupo


# ============================================================
# DEPURACION DE AMBIGUEDADES Y DUPLICADOS
# ============================================================

def depurar_candidatos(candidatos):
    por_matriz = defaultdict(list)
    for registro in candidatos:
        por_matriz[registro["matriz"].tobytes()].append(registro)

    ambiguas = []
    duplicados_misma_clase = []
    unicos = []

    for clave, registros in por_matriz.items():
        etiquetas = {r["etiqueta"] for r in registros}

        if len(etiquetas) > 1:
            ambiguas.append({
                "caracteres": sorted({r["caracter"] for r in registros}),
                "etiquetas": sorted(etiquetas),
                "matriz": registros[0]["matriz"],
            })
            continue

        # Si una matriz/clase aparece en varios grupos, se asigna
        # al primer grupo del orden declarado, evitando doble conteo.
        registros.sort(key=lambda r: ORDEN_GRUPOS.index(r["grupo"]))
        elegido = registros[0]
        unicos.append(elegido)

        if len(registros) > 1:
            duplicados_misma_clase.append({
                "caracter": elegido["caracter"],
                "grupos": [r["grupo"] for r in registros],
                "matriz": elegido["matriz"],
            })

    return unicos, ambiguas, duplicados_misma_clase


def limitar_muestras_por_clase(muestras):
    rng = np.random.default_rng(SEMILLA + 99991)
    grupos = defaultdict(list)

    for muestra in muestras:
        grupos[muestra["grupo"]].append(muestra)

    finales = defaultdict(list)
    for grupo in ORDEN_GRUPOS:
        por_clase = defaultdict(list)
        for muestra in grupos.get(grupo, []):
            por_clase[muestra["etiqueta"]].append(muestra)

        for clase in range(36):
            lista = por_clase.get(clase, [])
            if len(lista) > MUESTRAS_OBJETIVO_POR_CLASE:
                indices = rng.choice(
                    len(lista), MUESTRAS_OBJETIVO_POR_CLASE, replace=False
                )
                lista = [lista[int(i)] for i in sorted(indices)]
            finales[grupo].extend(lista)

    return finales


# ============================================================
# METRICAS
# ============================================================

def calcular_metricas(y_real, y_pred, probabilidades):
    matriz = np.zeros((36, 36), dtype=np.int64)
    np.add.at(matriz, (y_real, y_pred), 1)

    por_clase = []
    precisiones = []
    recalls = []
    f1s = []

    for clase in range(36):
        tp = int(matriz[clase, clase])
        soporte = int(matriz[clase].sum())
        predichos = int(matriz[:, clase].sum())

        precision = tp / predichos if predichos else 0.0
        recall = tp / soporte if soporte else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        if soporte:
            precisiones.append(precision)
            recalls.append(recall)
            f1s.append(f1)

        por_clase.append({
            "clase": CLASES[clase],
            "soporte": soporte,
            "aciertos": tp,
            "errores": soporte - tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    return {
        "muestras": int(len(y_real)),
        "aciertos": int(np.sum(y_real == y_pred)),
        "errores": int(np.sum(y_real != y_pred)),
        "accuracy": float(np.mean(y_real == y_pred)) if len(y_real) else None,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "macro_precision_clases_presentes": float(np.mean(precisiones)) if precisiones else None,
        "macro_recall_clases_presentes": float(np.mean(recalls)) if recalls else None,
        "macro_f1_clases_presentes": float(np.mean(f1s)) if f1s else None,
        "confianza_media": float(np.mean(np.max(probabilidades, axis=1))) if len(y_real) else None,
        "matriz_confusion": matriz,
        "por_clase": por_clase,
    }


# ============================================================
# VISUALIZACIONES
# ============================================================

def guardar_grilla_ejemplos(grupo, muestras, patrones):
    por_clase = {}
    for muestra in muestras:
        por_clase.setdefault(muestra["etiqueta"], muestra)

    fig, ejes = plt.subplots(6, 18, figsize=(22, 13))
    for clase in range(36):
        fila = clase // 6
        bloque = (clase % 6) * 3
        muestra = por_clase.get(clase)

        imagenes = [
            patrones[clase]["matriz"],
            muestra["base"] if muestra else None,
            muestra["matriz"] if muestra else None,
        ]
        titulos = [
            f"{CLASES[clase]} EPROM",
            "Base X_test",
            "Transformada",
        ]

        for offset, (imagen, titulo) in enumerate(zip(imagenes, titulos)):
            ax = ejes[fila, bloque + offset]
            if imagen is None:
                ax.text(0.5, 0.5, "Sin muestra", ha="center", va="center",
                        transform=ax.transAxes, fontsize=7)
            else:
                ax.imshow(imagen, cmap="binary", vmin=0, vmax=1,
                          interpolation="nearest")
            ax.set_title(titulo, fontsize=7)
            ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)
            ax.grid(which="minor", color="gray", linewidth=0.25)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"EPROM, base reservada de prueba y transformación: {grupo}",
        fontsize=13
    )
    fig.tight_layout()
    fig.savefig(
        RUTA_SALIDA / f"ejemplos_{grupo}.png",
        dpi=150, bbox_inches="tight"
    )
    plt.close(fig)


def guardar_matriz_confusion(matriz, nombre):
    suma = matriz.sum(axis=1, keepdims=True)
    normalizada = np.divide(
        matriz, suma, out=np.zeros_like(matriz, dtype=float), where=suma != 0
    )

    fig, ax = plt.subplots(figsize=(13, 11))
    imagen = ax.imshow(normalizada, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(imagen, ax=ax, label="Proporcion")
    ax.set_xticks(range(36))
    ax.set_yticks(range(36))
    ax.set_xticklabels(CLASES, rotation=90)
    ax.set_yticklabels(CLASES)
    ax.set_xlabel("Caracter predicho")
    ax.set_ylabel("Caracter real")
    ax.set_title(f"Matriz de confusion global - {nombre}")
    fig.tight_layout()
    fig.savefig(
        RUTA_SALIDA / f"matriz_confusion_global_{nombre.lower()}.png",
        dpi=170, bbox_inches="tight"
    )
    plt.close(fig)


def guardar_comparacion_grupos(metricas_por_modelo):
    fig, ax = plt.subplots(figsize=(15, 7))
    x = np.arange(len(ORDEN_GRUPOS))
    ancho = 0.38

    for indice, nombre in enumerate(("COMPACTA", "PROFUNDA")):
        valores = []
        for grupo in ORDEN_GRUPOS:
            valor = metricas_por_modelo[nombre].get(grupo, {}).get("accuracy")
            valores.append(0 if valor is None else valor * 100)
        ax.bar(
            x + (indice - 0.5) * ancho,
            valores,
            width=ancho,
            label=nombre
        )

    etiquetas = [g.replace("_", "\n") for g in ORDEN_GRUPOS]
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas, fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Robustez final: comparacion de las dos CNN")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        RUTA_SALIDA / "comparacion_accuracy_grupos.png",
        dpi=170, bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================
# EVALUACION DE MODELOS
# ============================================================

def evaluar_modelo(nombre, ruta_modelo, grupos):
    print(f"\nCargando modelo: {nombre}")
    modelo = tf.keras.models.load_model(ruta_modelo, compile=False)

    resumen_grupos = {}
    predicciones_por_clave = {}
    filas_metricas_clase = []

    todas_y = []
    todas_pred = []
    todas_prob = []
    tiempo_total = 0.0
    primera_muestra = next(
        (m for grupo in ORDEN_GRUPOS for m in grupos.get(grupo, [])),
        None
    )
    if primera_muestra is None:
        raise RuntimeError("No hay muestras para evaluar.")

    # Calentamiento excluido de todas las mediciones.
    entrada_calentamiento = (
        primera_muestra["matriz"].astype(np.float32).reshape(1, 8, 8, 1)
    )
    modelo.predict(entrada_calentamiento, verbose=0)

    for grupo in ORDEN_GRUPOS:
        muestras = grupos.get(grupo, [])
        n = len(muestras)

        if n == 0:
            resumen_grupos[grupo] = {
                "muestras": 0,
                "accuracy": None,
                "nota": "No se consiguieron muestras unicas para este grupo."
            }
            continue

        X = np.asarray(
            [m["matriz"] for m in muestras], dtype=np.float32
        ).reshape(-1, 8, 8, 1)
        y_real = np.asarray(
            [m["etiqueta"] for m in muestras], dtype=np.int64
        )

        inicio = time.perf_counter()
        probabilidades = modelo.predict(
            X, batch_size=BATCH_SIZE, verbose=0
        )
        tiempo_grupo = time.perf_counter() - inicio
        tiempo_total += tiempo_grupo

        if probabilidades.shape != (n, 36):
            raise ValueError(
                f"Salida inesperada de {nombre} en {grupo}: "
                f"{probabilidades.shape}"
            )
        if not np.isfinite(probabilidades).all():
            raise ValueError(f"{nombre} produjo probabilidades no finitas.")
        if not np.allclose(
            probabilidades.sum(axis=1), 1.0, atol=1e-3
        ):
            raise ValueError(f"Las salidas de {nombre} no parecen Softmax.")

        y_pred = np.argmax(probabilidades, axis=1)
        metricas = calcular_metricas(y_real, y_pred, probabilidades)
        matriz = metricas.pop("matriz_confusion")
        por_clase = metricas.pop("por_clase")

        metricas["tiempo_inferencia_segundos"] = float(tiempo_grupo)
        metricas["ms_por_muestra"] = float(1000 * tiempo_grupo / n)
        resumen_grupos[grupo] = metricas

        for dato in por_clase:
            if dato["soporte"]:
                filas_metricas_clase.append([
                    nombre, grupo, dato["clase"], dato["soporte"],
                    dato["aciertos"], dato["errores"], dato["precision"],
                    dato["recall"], dato["f1"]
                ])

        for i, muestra in enumerate(muestras):
            key = muestra["matriz"].tobytes()
            predicciones_por_clave[key] = {
                "prediccion": int(y_pred[i]),
                "confianza": float(np.max(probabilidades[i])),
                "top3": [
                    {
                        "clase": CLASES[int(k)],
                        "probabilidad": float(probabilidades[i, int(k)])
                    }
                    for k in np.argsort(probabilidades[i])[-3:][::-1]
                ],
            }

        todas_y.extend(y_real.tolist())
        todas_pred.extend(y_pred.tolist())
        todas_prob.extend(probabilidades.tolist())

        print(
            f"{nombre:8s} | {grupo:39s} | "
            f"{metricas['accuracy'] * 100:7.2f}% | "
            f"{n:4d} muestras | {tiempo_grupo:.4f} s"
        )

    probabilidades_globales = np.asarray(todas_prob, dtype=np.float32)
    metricas_globales = calcular_metricas(
        np.asarray(todas_y, dtype=np.int64),
        np.asarray(todas_pred, dtype=np.int64),
        probabilidades_globales
    )
    matriz_global = metricas_globales.pop("matriz_confusion")
    por_clase_global = metricas_globales.pop("por_clase")

    guardar_matriz_confusion(matriz_global, nombre)

    for dato in por_clase_global:
        if dato["soporte"]:
            filas_metricas_clase.append([
                nombre, "TOTAL", dato["clase"], dato["soporte"],
                dato["aciertos"], dato["errores"], dato["precision"],
                dato["recall"], dato["f1"]
            ])

    resumen = {
        "parametros": int(modelo.count_params()),
        "entrada_modelo": str(modelo.input_shape),
        "salida_modelo": str(modelo.output_shape),
        "por_grupo": resumen_grupos,
        "global": metricas_globales,
        "tiempo_inferencia_total_segundos": float(tiempo_total),
        "ms_por_muestra_global": float(
            1000 * tiempo_total / len(todas_y)
        ),
    }

    del modelo
    return resumen, predicciones_por_clave, filas_metricas_clase


# ============================================================
# GUARDADO DE RESULTADOS
# ============================================================

def guardar_csv(ruta, encabezados, filas):
    with open(ruta, "w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(encabezados)
        escritor.writerows(filas)


def guardar_resultados(fuentes, grupos, ambiguas, duplicados,
                       intentos_rechazados_dataset, resumen_modelos,
                       predicciones_modelos, metricas_clase,
                       hashes_antes, hashes_despues,
                       candidatos_por_grupo):
    filas_pred = []
    filas_muestras = []
    distribucion = []

    for grupo in ORDEN_GRUPOS:
        muestras = grupos.get(grupo, [])
        conteos = defaultdict(int)

        for muestra in muestras:
            clase = muestra["etiqueta"]
            conteos[clase] += 1

            bits = matriz_a_bits(muestra["matriz"])
            filas_base = matriz_a_filas(muestra["base"])
            filas_matriz = matriz_a_filas(muestra["matriz"])

            pred_c = predicciones_modelos["COMPACTA"][muestra["matriz"].tobytes()]
            pred_p = predicciones_modelos["PROFUNDA"][muestra["matriz"].tobytes()]

            fila_base = [
                grupo, muestra["caracter"], clase, muestra["direccion"],
                muestra["base_test_indice"], muestra["dx"], muestra["dy"],
                muestra["pixeles_extra_modificados"],
                int(np.count_nonzero(muestra["base"] != muestra["matriz"])),
                int(np.sum((muestra["base"] == 0) & (muestra["matriz"] == 1))),
                int(np.sum((muestra["base"] == 1) & (muestra["matriz"] == 0))),
                bits,
            ] + filas_base + filas_matriz

            filas_muestras.append(fila_base)

            fila_pred = [
                grupo, muestra["caracter"], clase, muestra["direccion"],
                muestra["base_test_indice"], muestra["dx"], muestra["dy"],
                muestra["pixeles_extra_modificados"],
                int(np.count_nonzero(muestra["base"] != muestra["matriz"])),
                int(np.sum((muestra["base"] == 0) & (muestra["matriz"] == 1))),
                int(np.sum((muestra["base"] == 1) & (muestra["matriz"] == 0))),
                bits,
                CLASES[pred_c["prediccion"]], pred_c["confianza"],
                pred_c["prediccion"] == clase,
                json.dumps(pred_c["top3"], ensure_ascii=False),
                CLASES[pred_p["prediccion"]], pred_p["confianza"],
                pred_p["prediccion"] == clase,
                json.dumps(pred_p["top3"], ensure_ascii=False),
            ]
            filas_pred.append(fila_pred)

        for clase in range(36):
            cantidad = conteos[clase]
            distribucion.append([
                grupo, CLASES[clase], cantidad,
                MUESTRAS_OBJETIVO_POR_CLASE,
                cantidad >= MUESTRAS_OBJETIVO_POR_CLASE
            ])

        guardar_grilla_ejemplos(
            grupo, muestras, fuentes["patrones"]
        )

    encabezados_base = (
        ["Grupo", "Caracter", "Etiqueta", "Direccion_EPROM",
         "Indice_base_X_test", "dx", "dy", "Pixeles_extra_modificados",
         "Distancia_Hamming_base", "Pixeles_agregados", "Pixeles_eliminados",
         "Matriz_64_bits"]
        + [f"Base_fila_{i}" for i in range(1, 9)]
        + [f"Transformada_fila_{i}" for i in range(1, 9)]
    )
    guardar_csv(
        RUTA_SALIDA / "muestras_robustez_final.csv",
        encabezados_base,
        filas_muestras
    )

    guardar_csv(
        RUTA_SALIDA / "predicciones_robustez_final.csv",
        [
            "Grupo", "Caracter_real", "Etiqueta_real", "Direccion_EPROM",
            "Indice_base_X_test", "dx", "dy", "Pixeles_extra_modificados",
            "Distancia_Hamming_base", "Pixeles_agregados", "Pixeles_eliminados",
            "Matriz_64_bits",
            "Pred_compacta", "Conf_compacta", "Correcto_compacta",
            "Top3_compacta",
            "Pred_profunda", "Conf_profunda", "Correcto_profunda",
            "Top3_profunda",
        ],
        filas_pred
    )

    guardar_csv(
        RUTA_SALIDA / "distribucion_muestras_por_clase.csv",
        ["Grupo", "Caracter", "Muestras", "Objetivo", "Objetivo_alcanzado"],
        distribucion
    )

    guardar_csv(
        RUTA_SALIDA / "metricas_por_clase_final.csv",
        [
            "Modelo", "Grupo", "Clase", "Soporte", "Aciertos", "Errores",
            "Precision", "Recall", "F1"
        ],
        metricas_clase
    )

    filas_ambiguas = []
    for registro in ambiguas:
        filas_ambiguas.append([
            ";".join(registro["caracteres"]),
            ";".join(str(v) for v in registro["etiquetas"]),
            matriz_a_bits(registro["matriz"]),
            "|".join(matriz_a_filas(registro["matriz"])),
        ])
    guardar_csv(
        RUTA_SALIDA / "matrices_ambiguas_final.csv",
        ["Caracteres", "Etiquetas", "Matriz_64_bits", "Matriz_8_filas"],
        filas_ambiguas
    )

    filas_duplicados = []
    for registro in duplicados:
        filas_duplicados.append([
            registro["caracter"],
            ";".join(registro["grupos"]),
            matriz_a_bits(registro["matriz"]),
        ])
    guardar_csv(
        RUTA_SALIDA / "duplicados_entre_grupos.csv",
        ["Caracter", "Grupos_en_que_aparecio", "Matriz_64_bits"],
        filas_duplicados
    )

    guardar_comparacion_grupos({
        nombre: resumen_modelos[nombre]["por_grupo"]
        for nombre in ("COMPACTA", "PROFUNDA")
    })

    informe = {
        "proyecto": "Reconocimiento CNN EPROM V3",
        "etapa": "10 - Robustez final",
        "fecha_generacion": time.strftime("%Y-%m-%d %H:%M:%S"),
        "semilla": SEMILLA,
        "metodo": (
            "Las perturbaciones se generan exclusivamente a partir de "
            "muestras de X_test reservadas del entrenamiento. Cada salida "
            "se excluye si ya aparece en train, val o test."
        ),
        "entrenamiento_realizado": False,
        "modelos_modificados": False,
        "dataset_modificado": False,
        "muestras_objetivo_por_clase_y_grupo": MUESTRAS_OBJETIVO_POR_CLASE,
        "candidatos_objetivo_por_clase_y_grupo": CANDIDATOS_POR_CLASE,
        "intentos_maximos_por_clase_y_grupo": INTENTOS_MAXIMOS_POR_CLASE,
        "cantidad_bases_test": int(len(fuentes["X_test"])),
        "cantidad_matrices_conocidas_excluidas": int(len(fuentes["conocidas"])),
        "candidatos_unicos_generados_por_grupo_antes_depuracion": candidatos_por_grupo,
        "intentos_rechazados_por_matriz_existente_en_dataset": int(intentos_rechazados_dataset),
        "matrices_ambiguas_descartadas": int(len(ambiguas)),
        "duplicados_misma_clase_entre_grupos": int(len(duplicados)),
        "muestras_finales_por_grupo": {
            grupo: int(len(grupos.get(grupo, []))) for grupo in ORDEN_GRUPOS
        },
        "muestras_finales_totales": int(
            sum(len(grupos.get(grupo, [])) for grupo in ORDEN_GRUPOS)
        ),
        "resultados_modelos": resumen_modelos,
        "hashes_sha256_antes": hashes_antes,
        "hashes_sha256_despues": hashes_despues,
        "integridad_archivos": {
            clave: hashes_antes[clave] == hashes_despues[clave]
            for clave in hashes_antes
        },
        "advertencia_metodologica": (
            "Las pruebas son perturbaciones nuevas derivadas de muestras "
            "reservadas de X_test; no constituyen datos capturados del "
            "hardware ni una prueba externa real. Las etiquetas se heredan "
            "de la muestra base. Las matrices severamente modificadas deben "
            "revisarse visualmente antes de afirmar que conservan la identidad "
            "del caracter."
        ),
    }

    with open(
        RUTA_SALIDA / "resumen_robustez_final.json",
        "w", encoding="utf-8"
    ) as archivo:
        json.dump(informe, archivo, ensure_ascii=False, indent=4)

    return informe


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():
    inicio_total = time.perf_counter()
    RUTA_SALIDA.mkdir(parents=True, exist_ok=True)

    print("=" * 82)
    print("ETAPA 10 - ULTIMA EVALUACION DE ROBUSTEZ CNN V3")
    print("=" * 82)
    print("No se entrena. No se guardan ni modifican modelos.")
    print("No se modifica el dataset original.")
    print("Ambas CNN evaluaran exactamente las mismas matrices.")

    fuentes = cargar_fuentes()

    hashes_antes = {
        "dataset": sha256_archivo(RUTA_DATASET),
        "memoria_patrones": sha256_archivo(RUTA_MEMORIA),
        "modelo_compacta": sha256_archivo(MODELOS["COMPACTA"]),
        "modelo_profunda": sha256_archivo(MODELOS["PROFUNDA"]),
    }
    if RUTA_METADATOS.exists():
        hashes_antes["metadatos_dataset"] = sha256_archivo(RUTA_METADATOS)

    candidatos, intentos_rechazados_dataset, candidatos_por_grupo = (
        generar_banco_candidatos(fuentes)
    )
    unicos, ambiguas, duplicados = depurar_candidatos(candidatos)
    grupos = limitar_muestras_por_clase(unicos)

    print("\n" + "=" * 82)
    print("MUESTRAS FINALES POR GRUPO")
    print("=" * 82)
    for grupo in ORDEN_GRUPOS:
        muestras = grupos.get(grupo, [])
        conteos = defaultdict(int)
        for muestra in muestras:
            conteos[muestra["etiqueta"]] += 1
        clases_completas = sum(
            1 for clase in range(36)
            if conteos[clase] >= MUESTRAS_OBJETIVO_POR_CLASE
        )
        print(
            f"{grupo:39s}: {len(muestras):4d} muestras | "
            f"{clases_completas}/36 clases con objetivo completo"
        )

    if not any(grupos.values()):
        raise RuntimeError("No se generaron muestras finales.")

    claves_finales = []
    for grupo in ORDEN_GRUPOS:
        for muestra in grupos.get(grupo, []):
            clave = muestra["matriz"].tobytes()
            if clave in fuentes["conocidas"]:
                raise RuntimeError(
                    "Se detecto una matriz final que ya existia en train/val/test."
                )
            claves_finales.append(clave)

    if len(claves_finales) != len(set(claves_finales)):
        raise RuntimeError(
            "Se detectaron duplicados entre grupos en el conjunto final."
        )

    print(
        "Verificacion previa: matrices finales nuevas y sin duplicados: OK"
    )

    resumen_modelos = {}
    predicciones_modelos = {}
    metricas_clase = []

    for nombre in ("COMPACTA", "PROFUNDA"):
        resumen, predicciones, filas_clase = evaluar_modelo(
            nombre, MODELOS[nombre], grupos
        )
        resumen_modelos[nombre] = resumen
        predicciones_modelos[nombre] = predicciones
        metricas_clase.extend(filas_clase)

    hashes_despues = {
        "dataset": sha256_archivo(RUTA_DATASET),
        "memoria_patrones": sha256_archivo(RUTA_MEMORIA),
        "modelo_compacta": sha256_archivo(MODELOS["COMPACTA"]),
        "modelo_profunda": sha256_archivo(MODELOS["PROFUNDA"]),
    }
    if RUTA_METADATOS.exists():
        hashes_despues["metadatos_dataset"] = sha256_archivo(RUTA_METADATOS)

    informe = guardar_resultados(
        fuentes, grupos, ambiguas, duplicados,
        intentos_rechazados_dataset, resumen_modelos,
        predicciones_modelos, metricas_clase,
        hashes_antes, hashes_despues, candidatos_por_grupo
    )

    tiempo_total = time.perf_counter() - inicio_total

    print("\n" + "=" * 82)
    print("ETAPA 10 - ULTIMAS PRUEBAS DE ROBUSTEZ COMPLETADAS")
    print("=" * 82)
    print("Muestras finales:", informe["muestras_finales_totales"])
    print("Matrices ambiguas descartadas:", len(ambiguas))
    print("Duplicados entre grupos descartados:", len(duplicados))
    print("\nRESULTADO GLOBAL")
    for nombre in ("COMPACTA", "PROFUNDA"):
        globales = resumen_modelos[nombre]["global"]
        print(
            f"{nombre:8s}: Accuracy {globales['accuracy'] * 100:.2f}% | "
            f"Macro F1 {globales['macro_f1_clases_presentes'] * 100:.2f}%"
        )

    print("\nIntegridad de dataset y modelos:")
    for clave, coincide in informe["integridad_archivos"].items():
        print(f"  {clave}: {'OK' if coincide else 'CAMBIO DETECTADO'}")

    print("\nResultados guardados en:", RUTA_SALIDA)
    print("Informe:", RUTA_SALIDA / "resumen_robustez_final.json")
    print("Predicciones:", RUTA_SALIDA / "predicciones_robustez_final.csv")
    print("Matrices completas:", RUTA_SALIDA / "muestras_robustez_final.csv")
    print("Tiempo total:", round(tiempo_total, 2), "segundos")

    if not all(informe["integridad_archivos"].values()):
        raise RuntimeError(
            "La verificacion SHA-256 detecto un cambio en un archivo protegido."
        )


if __name__ == "__main__":
    main()
