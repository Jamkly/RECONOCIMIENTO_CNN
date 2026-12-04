"""
Evaluacion independiente de robustez para las CNN V3.

No entrena ni modifica los modelos.
Genera perturbaciones a partir de los 36 patrones originales, excluye
matrices presentes en train/val/test y descarta colisiones entre clases.
Los resultados se guardan en etapa10_robustez para no sobrescribir etapa9.
"""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf


# ============================================================
# CONFIGURACION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_DATASET = (
    BASE_DIR / "datos" / "reconocimiento" / "v3"
    / "dataset_reconocimiento_v3.npz"
)
RUTA_MEMORIA = BASE_DIR / "memoria" / "patrones.json"
RUTA_MODELOS = BASE_DIR / "modelos" / "v3"
RUTA_SALIDA = (
    BASE_DIR / "resultados" / "reconocimiento" / "v3"
    / "etapa10_robustez"
)

MODELOS = {
    "COMPACTA": RUTA_MODELOS / "cnn_compacta_v3.keras",
    "PROFUNDA": RUTA_MODELOS / "cnn_profunda_v3.keras",
}

CLASES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SEMILLA = 20261204
MUESTRAS_POR_CLASE = 12
INTENTOS_MAXIMOS = 2500

# Si una matriz aparece en varios grupos, se conserva en el primero.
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


# ============================================================
# CARGA Y VALIDACION
# ============================================================

def cargar_datos():
    if not RUTA_DATASET.exists():
        raise FileNotFoundError(RUTA_DATASET)
    if not RUTA_MEMORIA.exists():
        raise FileNotFoundError(RUTA_MEMORIA)

    datos = np.load(RUTA_DATASET)
    X_train = datos["X_train"]
    X_val = datos["X_val"]
    X_test = datos["X_test"]

    for nombre, X in (
        ("train", X_train), ("val", X_val), ("test", X_test)
    ):
        if X.ndim != 4 or X.shape[1:] != (8, 8, 1):
            raise ValueError(f"Forma incorrecta en {nombre}: {X.shape}")
        if not np.isin(X, [0, 1]).all():
            raise ValueError(f"Hay valores no binarios en {nombre}")

    with open(RUTA_MEMORIA, "r", encoding="utf-8") as f:
        memoria = json.load(f)

    patrones = memoria.get("patrones", [])
    if len(patrones) != 36:
        raise ValueError("Se esperaban 36 patrones originales.")

    patrones = sorted(patrones, key=lambda p: int(p["etiqueta"]))

    for i, patron in enumerate(patrones):
        if int(patron["etiqueta"]) != i:
            raise ValueError("Las etiquetas deben ir de 0 a 35.")
        matriz = np.asarray(patron["matriz"], dtype=np.uint8)
        if matriz.shape != (8, 8) or not np.isin(matriz, [0, 1]).all():
            raise ValueError(f"Patron original invalido: {patron['caracter']}")
        patron["matriz"] = matriz

    conocidas = set()
    for X in (X_train, X_val, X_test):
        for muestra in X:
            conocidas.add(
                np.asarray(muestra).reshape(8, 8).astype(np.uint8).tobytes()
            )

    print("Dataset V3 validado.")
    print("Train:", X_train.shape, "| Val:", X_val.shape, "| Test:", X_test.shape)
    print("Patrones originales:", len(patrones))
    print("Matrices ya existentes excluidas:", len(conocidas))
    return patrones, conocidas


# ============================================================
# OPERACIONES SOBRE MATRICES
# ============================================================

def desplazar_sin_recortar(matriz, dx, dy):
    """Desplaza la matriz; devuelve None si algun pixel sale del marco."""
    coords = np.argwhere(matriz == 1)
    if len(coords) == 0:
        return None

    ny = coords[:, 0] + dy
    nx = coords[:, 1] + dx

    if (
        np.any(ny < 0) or np.any(ny > 7)
        or np.any(nx < 0) or np.any(nx > 7)
    ):
        return None

    resultado = np.zeros((8, 8), dtype=np.uint8)
    resultado[ny, nx] = 1
    return resultado


def contar_componentes(matriz):
    """Cuenta componentes con conectividad de 8 vecinos."""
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


def cambiar_un_pixel_controlado(matriz, rng, componentes_base):
    """
    Agrega un pixel adyacente o elimina uno no critico.
    Conserva la cantidad de componentes conectados.
    """
    opciones = []

    for y in range(8):
        for x in range(8):
            prueba = matriz.copy()

            if matriz[y, x] == 0 and contar_vecinos(matriz, y, x) >= 1:
                prueba[y, x] = 1
            elif matriz[y, x] == 1 and contar_vecinos(matriz, y, x) >= 2:
                prueba[y, x] = 0
            else:
                continue

            if (
                not np.array_equal(prueba, matriz)
                and contar_componentes(prueba) == componentes_base
                and int(prueba.sum()) >= 2
            ):
                opciones.append(prueba)

    if not opciones:
        return None
    return opciones[int(rng.integers(0, len(opciones)))]


def generar_alteracion_local(original, cantidad, rng):
    actual = original.copy()
    componentes_base = contar_componentes(original)

    for _ in range(cantidad):
        siguiente = cambiar_un_pixel_controlado(
            actual, rng, componentes_base
        )
        if siguiente is None:
            return None
        actual = siguiente

    # Exige exactamente 1, 2 o 3 bits diferentes del original.
    if int(np.count_nonzero(actual != original)) != cantidad:
        return None
    return actual


def generar_segmento_eliminado(original, cantidad, rng):
    """
    Busca un grupo contiguo de 2 o 3 pixeles encendidos y lo elimina.
    Acepta el resultado solo si conserva la conectividad global.
    """
    coords = [tuple(p) for p in np.argwhere(original == 1)]
    if len(coords) <= cantidad + 1:
        return None

    componentes_base = contar_componentes(original)

    for _ in range(100):
        inicio = coords[int(rng.integers(0, len(coords)))]
        segmento = [inicio]
        frontera = set()

        while len(segmento) < cantidad:
            y, x = segmento[-1]
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    p = (y + dy, x + dx)
                    if (
                        0 <= p[0] < 8 and 0 <= p[1] < 8
                        and original[p] == 1 and p not in segmento
                    ):
                        frontera.add(p)

            if not frontera:
                break

            candidatos = list(frontera)
            siguiente = candidatos[int(rng.integers(0, len(candidatos)))]
            segmento.append(siguiente)
            frontera.discard(siguiente)

        if len(segmento) != cantidad:
            continue

        prueba = original.copy()
        for y, x in segmento:
            prueba[y, x] = 0

        if (
            prueba.sum() >= 2
            and contar_componentes(prueba) == componentes_base
        ):
            return prueba

    return None


# ============================================================
# GENERACION DE CANDIDATOS
# ============================================================

def crear_registro(grupo, patron, matriz, dx=0, dy=0, cambios=0):
    return {
        "grupo": grupo,
        "etiqueta": int(patron["etiqueta"]),
        "caracter": str(patron["caracter"]),
        "direccion": int(patron.get("direccion_real", -1)),
        "dx": int(dx),
        "dy": int(dy),
        "pixeles_modificados": int(cambios),
        "matriz": np.asarray(matriz, dtype=np.uint8),
    }


def generar_candidatos(patrones, conocidas):
    rng = np.random.default_rng(SEMILLA)
    candidatos = []
    duplicados_dataset = 0

    # A. Desplazamientos exactos sin recortar pixeles.
    for grupo, desplazamientos in DESPLAZAMIENTOS.items():
        for patron in patrones:
            for dx, dy in desplazamientos:
                nueva = desplazar_sin_recortar(patron["matriz"], dx, dy)
                if nueva is None:
                    continue
                if nueva.tobytes() in conocidas:
                    duplicados_dataset += 1
                    continue
                candidatos.append(
                    crear_registro(grupo, patron, nueva, dx, dy, 0)
                )

    # B. Alteraciones locales de 1, 2 y 3 pixeles.
    for cantidad in (1, 2, 3):
        grupo = f"alteracion_{cantidad}_pixel"
        for patron in patrones:
            aceptadas = 0
            for _ in range(INTENTOS_MAXIMOS):
                if aceptadas >= MUESTRAS_POR_CLASE:
                    break
                nueva = generar_alteracion_local(
                    patron["matriz"], cantidad, rng
                )
                if nueva is None:
                    continue
                if nueva.tobytes() in conocidas:
                    duplicados_dataset += 1
                    continue
                candidatos.append(
                    crear_registro(grupo, patron, nueva, cambios=cantidad)
                )
                aceptadas += 1

    # C. Eliminacion parcial de trazos de 2 y 3 pixeles contiguos.
    for cantidad in (2, 3):
        grupo = f"segmento_eliminado_{cantidad}_pixeles"
        for patron in patrones:
            aceptadas = 0
            for _ in range(INTENTOS_MAXIMOS):
                if aceptadas >= MUESTRAS_POR_CLASE:
                    break
                nueva = generar_segmento_eliminado(
                    patron["matriz"], cantidad, rng
                )
                if nueva is None:
                    continue
                if nueva.tobytes() in conocidas:
                    duplicados_dataset += 1
                    continue
                candidatos.append(
                    crear_registro(grupo, patron, nueva, cambios=cantidad)
                )
                aceptadas += 1

    # D. Combinacion: desplazamiento valido de una casilla + cambio local.
    grupo = "combinacion_desplazamiento_y_pixel"
    desplazamientos_1 = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]

    for patron in patrones:
        aceptadas = 0
        for _ in range(INTENTOS_MAXIMOS):
            if aceptadas >= MUESTRAS_POR_CLASE:
                break

            dx, dy = desplazamientos_1[
                int(rng.integers(0, len(desplazamientos_1)))
            ]
            desplazada = desplazar_sin_recortar(
                patron["matriz"], dx, dy
            )
            if desplazada is None:
                continue

            componentes = contar_componentes(desplazada)
            nueva = cambiar_un_pixel_controlado(
                desplazada, rng, componentes
            )
            if nueva is None:
                continue
            if nueva.tobytes() in conocidas:
                duplicados_dataset += 1
                continue

            candidatos.append(
                crear_registro(
                    grupo, patron, nueva, dx, dy, cambios=1
                )
            )
            aceptadas += 1

    # Eliminar matrices ambiguas entre clases y duplicados entre grupos.
    por_matriz = defaultdict(list)
    for registro in candidatos:
        por_matriz[registro["matriz"].tobytes()].append(registro)

    ambiguas = []
    unicos = []
    duplicados_mismo_caracter = 0

    for registros in por_matriz.values():
        etiquetas = {r["etiqueta"] for r in registros}

        if len(etiquetas) > 1:
            ambiguas.append({
                "caracteres": sorted({r["caracter"] for r in registros}),
                "matriz": registros[0]["matriz"],
            })
            continue

        # La misma matriz/clase se conserva en el primer grupo generado.
        unicos.append(registros[0])
        duplicados_mismo_caracter += max(0, len(registros) - 1)

    print("\nGENERACION DE PRUEBAS")
    print("Candidatos generados:", len(candidatos))
    print("Duplicados del dataset excluidos:", duplicados_dataset)
    print("Matrices ambiguas entre clases:", len(ambiguas))
    print("Duplicados entre grupos/clase:", duplicados_mismo_caracter)
    print("Matrices unicas aceptadas:", len(unicos))

    return unicos, ambiguas, duplicados_dataset


# ============================================================
# METRICAS Y PREDICCIONES
# ============================================================

def calcular_metricas(y_real, y_pred, probabilidades):
    matriz = np.zeros((36, 36), dtype=np.int64)
    np.add.at(matriz, (y_real, y_pred), 1)

    f1_presentes = []
    por_clase = []

    for i in range(36):
        tp = int(matriz[i, i])
        soporte = int(matriz[i].sum())
        predichos = int(matriz[:, i].sum())

        precision = tp / predichos if predichos else 0.0
        recall = tp / soporte if soporte else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        if soporte:
            f1_presentes.append(f1)

        por_clase.append({
            "clase": CLASES[i],
            "soporte": soporte,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    return {
        "accuracy": float(np.mean(y_real == y_pred)),
        "macro_f1_clases_presentes": (
            float(np.mean(f1_presentes)) if f1_presentes else 0.0
        ),
        "matriz_confusion": matriz,
        "por_clase": por_clase,
        "confianza_media": float(np.mean(np.max(probabilidades, axis=1))),
    }


def guardar_grilla(grupo, muestras, patrones_por_etiqueta):
    """Compara el patron original y una perturbacion de cada clase."""
    por_clase = {}
    for muestra in muestras:
        por_clase.setdefault(muestra["etiqueta"], muestra)

    fig, ejes = plt.subplots(6, 12, figsize=(18, 10))
    for clase in range(36):
        ax_original = ejes[clase // 6, (clase % 6) * 2]
        ax_modificado = ejes[clase // 6, (clase % 6) * 2 + 1]

        original = patrones_por_etiqueta[clase]["matriz"]
        ax_original.imshow(
            original, cmap="binary", vmin=0, vmax=1,
            interpolation="nearest"
        )
        ax_original.set_title(f"{CLASES[clase]} original", fontsize=7)

        if clase in por_clase:
            ax_modificado.imshow(
                por_clase[clase]["matriz"],
                cmap="binary", vmin=0, vmax=1,
                interpolation="nearest"
            )
            ax_modificado.set_title(
                f"{CLASES[clase]} modificada", fontsize=7
            )
        else:
            ax_modificado.text(
                0.5, 0.5, "Sin muestra", ha="center", va="center",
                transform=ax_modificado.transAxes, fontsize=7
            )

        for ax in (ax_original, ax_modificado):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)
            ax.grid(which="minor", color="gray", linewidth=0.25)

    fig.suptitle(
        f"Patrones originales y perturbados: {grupo}", fontsize=13
    )
    fig.tight_layout()
    ruta = RUTA_SALIDA / f"ejemplos_{grupo}.png"
    fig.savefig(ruta, dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluar_modelo(nombre, modelo, grupos):
    resumen = {}
    filas_csv = []
    filas_clase = []

    # Calentamiento previo a medir tiempos.
    primera = next((m for lista in grupos.values() for m in lista), None)
    if primera is not None:
        entrada = primera["matriz"].astype(np.float32).reshape(1, 8, 8, 1)
        modelo.predict(entrada, verbose=0)

    for grupo, muestras in grupos.items():
        if not muestras:
            resumen[grupo] = {"muestras": 0, "accuracy": None}
            continue

        X = np.asarray(
            [m["matriz"] for m in muestras], dtype=np.float32
        ).reshape(-1, 8, 8, 1)
        y = np.asarray(
            [m["etiqueta"] for m in muestras], dtype=np.int64
        )

        inicio = time.perf_counter()
        probabilidades = modelo.predict(X, batch_size=32, verbose=0)
        tiempo = time.perf_counter() - inicio
        predicciones = np.argmax(probabilidades, axis=1)

        metricas = calcular_metricas(y, predicciones, probabilidades)
        metricas["muestras"] = int(len(y))
        metricas["tiempo_inferencia_segundos"] = float(tiempo)
        metricas["ms_por_muestra"] = float(1000 * tiempo / len(y))

        resumen[grupo] = {
            k: v for k, v in metricas.items()
            if k not in ("matriz_confusion", "por_clase")
        }

        for i, muestra in enumerate(muestras):
            filas_csv.append([
                nombre, grupo, muestra["caracter"], muestra["direccion"],
                muestra["dx"], muestra["dy"],
                muestra["pixeles_modificados"], CLASES[y[i]],
                CLASES[predicciones[i]], bool(y[i] == predicciones[i]),
                float(np.max(probabilidades[i])),
            ])

        for dato in metricas["por_clase"]:
            if dato["soporte"]:
                filas_clase.append([
                    nombre, grupo, dato["clase"], dato["soporte"],
                    dato["precision"], dato["recall"], dato["f1"]
                ])

        print(
            f"{nombre:8s} | {grupo:43s} | "
            f"{metricas['accuracy'] * 100:7.2f}% | "
            f"{len(y):4d} muestras | {tiempo:.4f} s"
        )

    return resumen, filas_csv, filas_clase


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():
    inicio_total = time.perf_counter()
    RUTA_SALIDA.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("ETAPA 10 - PRUEBAS INDEPENDIENTES DE ROBUSTEZ CNN V3")
    print("=" * 76)
    print("No se realiza entrenamiento ni se modifican modelos.")

    patrones, conocidas = cargar_datos()
    muestras, ambiguas, duplicados_dataset = generar_candidatos(
        patrones, conocidas
    )

    grupos = defaultdict(list)
    for muestra in muestras:
        grupos[muestra["grupo"]].append(muestra)

    # Guardar matrices ambiguas para auditoria.
    ruta_ambiguas = RUTA_SALIDA / "matrices_ambiguas.csv"
    with open(ruta_ambiguas, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        escritor.writerow(["Caracteres_ambiguos", "Matriz_8x8"])
        for registro in ambiguas:
            texto = "/".join(
                "".join(str(int(v)) for v in fila)
                for fila in registro["matriz"]
            )
            escritor.writerow([";".join(registro["caracteres"]), texto])

    print("\nCANTIDAD DE MUESTRAS POR GRUPO")
    for grupo in sorted(grupos):
        print(f"{grupo:43s}: {len(grupos[grupo])}")

    patrones_por_etiqueta = {
        int(p["etiqueta"]): p for p in patrones
    }
    for grupo, lista in grupos.items():
        guardar_grilla(grupo, lista, patrones_por_etiqueta)

    resumen_modelos = {}
    todas_filas = []
    todas_filas_clase = []

    for nombre, ruta in MODELOS.items():
        if not ruta.exists():
            raise FileNotFoundError(ruta)

        print(f"\nCargando modelo: {nombre}")
        modelo = tf.keras.models.load_model(ruta, compile=False)

        resumen, filas, filas_clase = evaluar_modelo(
            nombre, modelo, grupos
        )
        resumen_modelos[nombre] = resumen
        todas_filas.extend(filas)
        todas_filas_clase.extend(filas_clase)
        del modelo

    ruta_pred = RUTA_SALIDA / "predicciones_robustez.csv"
    with open(ruta_pred, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        escritor.writerow([
            "Modelo", "Grupo", "Caracter_original", "Direccion",
            "dx", "dy", "Pixeles_modificados", "Clase_real",
            "Clase_predicha", "Correcto", "Confianza"
        ])
        escritor.writerows(todas_filas)

    ruta_clase = RUTA_SALIDA / "metricas_por_clase_robustez.csv"
    with open(ruta_clase, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        escritor.writerow([
            "Modelo", "Grupo", "Clase", "Soporte",
            "Precision", "Recall", "F1"
        ])
        escritor.writerows(todas_filas_clase)

    informe = {
        "version": "CNN V3",
        "etapa": "10 - Robustez",
        "semilla": SEMILLA,
        "muestras_objetivo_por_clase_y_grupo": MUESTRAS_POR_CLASE,
        "intentos_maximos_por_clase": INTENTOS_MAXIMOS,
        "patrones_base": len(patrones),
        "matrices_conocidas_excluidas": len(conocidas),
        "duplicados_dataset_excluidos": duplicados_dataset,
        "matrices_ambiguas_descartadas": len(ambiguas),
        "muestras_aceptadas": len(muestras),
        "distribucion_grupos": {
            grupo: len(lista) for grupo, lista in sorted(grupos.items())
        },
        "resultados_modelos": resumen_modelos,
        "nota": (
            "Las etiquetas de las perturbaciones heredan el caracter original. "
            "Las modificaciones severas requieren inspeccion visual humana. "
            "Esta prueba mide robustez ante transformaciones controladas y "
            "no sustituye una validacion con matrices reales del hardware."
        ),
        "tiempo_total_segundos": float(
            time.perf_counter() - inicio_total
        ),
    }

    ruta_json = RUTA_SALIDA / "resumen_robustez_v3.json"
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(informe, f, ensure_ascii=False, indent=4)

    print("\n" + "=" * 76)
    print("ETAPA 10 - ROBUSTEZ COMPLETADA")
    print("=" * 76)
    print("Resultados guardados en:", RUTA_SALIDA)
    print("Informe:", ruta_json)
    print("Predicciones:", ruta_pred)
    print("Metricas por clase:", ruta_clase)
    print("Tiempo total:", round(informe["tiempo_total_segundos"], 2), "s")
    print("\nIMPORTANTE: revisar visualmente las matrices modificadas antes")
    print("de interpretar como definitivas las etiquetas heredadas.")


if __name__ == "__main__":
    main()
