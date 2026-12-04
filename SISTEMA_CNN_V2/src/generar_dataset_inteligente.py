
import json
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURACION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_MEMORIA = BASE_DIR / "memoria" / "patrones.json"
RUTA_SALIDA = BASE_DIR / "datos" / "reconocimiento" / "aumentados"
RUTA_GRAFICAS = BASE_DIR / "resultados" / "reconocimiento"

SEMILLA = 20261203

MUESTRAS_ENTRENAMIENTO = 1000
MUESTRAS_VALIDACION = 200
MUESTRAS_PRUEBA = 200

PROBABILIDAD_DESPLAZAMIENTO = 0.75
PROBABILIDAD_CAMBIO_PIXEL = 0.30
DESPLAZAMIENTO_MAXIMO = 2


# ============================================================
# CARGAR PATRONES EPROM
# ============================================================

def cargar_patrones():

    if not RUTA_MEMORIA.exists():
        raise FileNotFoundError(f"No se encontro: {RUTA_MEMORIA}")

    with open(RUTA_MEMORIA, "r", encoding="utf-8") as archivo:
        datos = json.load(archivo)

    if datos.get("numero_clases") != 36:
        raise ValueError("Se esperaban exactamente 36 clases.")

    patrones = datos.get("patrones", [])

    if len(patrones) != 36:
        raise ValueError("El archivo no contiene 36 patrones.")

    matrices = []
    etiquetas = []
    caracteres = []
    direcciones = []

    for patron in patrones:

        matriz = np.asarray(patron["matriz"], dtype=np.uint8)

        if matriz.shape != (8, 8):
            raise ValueError(
                f"Dimension incorrecta en {patron['caracter']}"
            )

        if not np.isin(matriz, [0, 1]).all():
            raise ValueError(
                f"Valores no binarios en {patron['caracter']}"
            )

        matrices.append(matriz)
        etiquetas.append(int(patron["etiqueta"]))
        caracteres.append(str(patron["caracter"]))
        direcciones.append(int(patron["direccion_real"]))

    if sorted(etiquetas) != list(range(36)):
        raise ValueError("Las etiquetas deben ser del 0 al 35.")

    print("Patrones originales cargados:", len(matrices))

    return (
        np.asarray(matrices, dtype=np.uint8),
        np.asarray(etiquetas, dtype=np.uint8),
        caracteres,
        direcciones
    )


# ============================================================
# CONTAR COMPONENTES CONECTADOS
# ============================================================

def contar_componentes(matriz):

    visitados = np.zeros((8, 8), dtype=bool)
    componentes = 0

    for y in range(8):
        for x in range(8):

            if matriz[y, x] == 0 or visitados[y, x]:
                continue

            componentes += 1
            pila = [(y, x)]
            visitados[y, x] = True

            while pila:

                cy, cx = pila.pop()

                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):

                        if dy == 0 and dx == 0:
                            continue

                        ny = cy + dy
                        nx = cx + dx

                        if 0 <= ny < 8 and 0 <= nx < 8:

                            if matriz[ny, nx] == 1 and not visitados[ny, nx]:
                                visitados[ny, nx] = True
                                pila.append((ny, nx))

    return componentes


def contar_vecinos(matriz, y, x):

    total = 0

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):

            if dy == 0 and dx == 0:
                continue

            ny = y + dy
            nx = x + dx

            if 0 <= ny < 8 and 0 <= nx < 8:
                total += int(matriz[ny, nx])

    return total


# ============================================================
# DESPLAZAMIENTO SIN PERDER PIXELES
# ============================================================

def desplazar_matriz(matriz, dx, dy):

    resultado = np.zeros((8, 8), dtype=np.uint8)

    yd0 = max(0, dy)
    yd1 = min(8, 8 + dy)

    xd0 = max(0, dx)
    xd1 = min(8, 8 + dx)

    yo0 = max(0, -dy)
    yo1 = min(8, 8 - dy)

    xo0 = max(0, -dx)
    xo1 = min(8, 8 - dx)

    resultado[yd0:yd1, xd0:xd1] = matriz[yo0:yo1, xo0:xo1]

    return resultado


def desplazar_controlado(matriz, rng):

    coordenadas = np.argwhere(matriz == 1)

    if len(coordenadas) == 0:
        return matriz.copy(), 0, 0

    min_y, min_x = coordenadas.min(axis=0)
    max_y, max_x = coordenadas.max(axis=0)

    desplazamientos = []
    pesos = []

    for dy in range(-DESPLAZAMIENTO_MAXIMO, DESPLAZAMIENTO_MAXIMO + 1):
        for dx in range(-DESPLAZAMIENTO_MAXIMO, DESPLAZAMIENTO_MAXIMO + 1):

            if dx == 0 and dy == 0:
                continue

            # No permitir que el caracter salga de la matriz.
            if min_x + dx < 0 or max_x + dx > 7:
                continue

            if min_y + dy < 0 or max_y + dy > 7:
                continue

            distancia = abs(dx) + abs(dy)

            if distancia == 1:
                peso = 6.0
            elif distancia == 2:
                peso = 3.0
            elif distancia == 3:
                peso = 1.5
            else:
                peso = 0.75

            desplazamientos.append((dx, dy))
            pesos.append(peso)

    if not desplazamientos:
        return matriz.copy(), 0, 0

    pesos = np.asarray(pesos, dtype=float)
    pesos /= pesos.sum()

    indice = rng.choice(len(desplazamientos), p=pesos)

    dx, dy = desplazamientos[indice]

    resultado = desplazar_matriz(matriz, dx, dy)

    if int(resultado.sum()) != int(matriz.sum()):
        raise RuntimeError("El desplazamiento perdio pixeles.")

    return resultado, dx, dy


# ============================================================
# MODIFICAR COMO MAXIMO UN PIXEL
# ============================================================

def cambiar_un_pixel(matriz, rng):

    resultado = matriz.copy()
    componentes_originales = contar_componentes(resultado)

    agregar = bool(rng.integers(0, 2))

    if agregar:

        candidatos = []

        for y in range(8):
            for x in range(8):

                if resultado[y, x] == 0:

                    vecinos = contar_vecinos(resultado, y, x)

                    if vecinos >= 1:
                        candidatos.append((y, x))

        # Ocasionalmente se permite un pixel aislado.
        if not candidatos or rng.random() < 0.10:

            aislados = [
                (y, x)
                for y in range(8)
                for x in range(8)
                if resultado[y, x] == 0
                and contar_vecinos(resultado, y, x) == 0
            ]

            if aislados and rng.random() < 0.50:
                candidatos = aislados

        if not candidatos:
            return resultado, "sin_cambio"

        orden = rng.permutation(len(candidatos))

        for indice in orden:

            y, x = candidatos[indice]

            prueba = resultado.copy()
            prueba[y, x] = 1

            componentes_nuevos = contar_componentes(prueba)

            if componentes_nuevos <= componentes_originales + 1:
                return prueba, "pixel_agregado"

    else:

        candidatos = []

        for y in range(8):
            for x in range(8):

                if resultado[y, x] == 1:

                    if contar_vecinos(resultado, y, x) >= 2:
                        candidatos.append((y, x))

        if not candidatos:
            return resultado, "sin_cambio"

        orden = rng.permutation(len(candidatos))

        for indice in orden:

            y, x = candidatos[indice]

            prueba = resultado.copy()
            prueba[y, x] = 0

            if prueba.sum() < 2:
                continue

            # Evitar que la eliminacion divida el caracter.
            if contar_componentes(prueba) == componentes_originales:
                return prueba, "pixel_eliminado"

    return resultado, "sin_cambio"


# ============================================================
# GENERAR VARIACION
# ============================================================

def generar_variacion(matriz, rng):

    resultado = matriz.copy()

    if rng.random() < PROBABILIDAD_DESPLAZAMIENTO:

        resultado, _, _ = desplazar_controlado(resultado, rng)

    # Como maximo se modifica un pixel adicional.
    if rng.random() < PROBABILIDAD_CAMBIO_PIXEL:

        resultado, _ = cambiar_un_pixel(resultado, rng)

    if resultado.sum() == 0:
        return matriz.copy()

    return resultado


# ============================================================
# GENERAR CADA CONJUNTO
# ============================================================

def generar_conjunto(
    matrices,
    etiquetas,
    muestras_por_clase,
    rng,
    nombre,
    incluir_originales=False
):

    X = []
    y = []

    total = len(matrices) * muestras_por_clase

    print(f"\nGenerando conjunto: {nombre}")
    print(f"Muestras solicitadas: {total}")

    for indice, (matriz, etiqueta) in enumerate(zip(matrices, etiquetas)):

        for numero in range(muestras_por_clase):

            # Incluir el patron original una vez en entrenamiento.
            if incluir_originales and numero == 0:
                muestra = matriz.copy()
            else:
                muestra = generar_variacion(matriz, rng)

            X.append(muestra)
            y.append(etiqueta)

        if (indice + 1) % 6 == 0:
            print(f"Clases procesadas: {indice + 1}/36")

    X = np.asarray(X, dtype=np.uint8)
    y = np.asarray(y, dtype=np.uint8)

    orden = rng.permutation(len(X))

    X = X[orden]
    y = y[orden]

    X = X.reshape(-1, 8, 8, 1)

    print("Conjunto generado:", X.shape)

    return X, y


# ============================================================
# VERIFICAR DATASET
# ============================================================

def verificar_conjunto(X, y, muestras_por_clase, nombre):

    assert X.shape == (36 * muestras_por_clase, 8, 8, 1)
    assert len(X) == len(y)
    assert np.isin(X, [0, 1]).all()
    assert set(np.unique(y).tolist()) == set(range(36))

    conteo = np.bincount(y, minlength=36)

    if not np.all(conteo == muestras_por_clase):
        raise ValueError(f"Distribucion desigual en {nombre}.")

    unicas_por_clase = []

    for clase in range(36):

        muestras_clase = X[y == clase].reshape(-1, 64)

        cantidad_unicas = len(
            np.unique(muestras_clase, axis=0)
        )

        unicas_por_clase.append(cantidad_unicas)

    print(f"\nVERIFICACION {nombre}: CORRECTA")
    print("Forma:", X.shape)
    print("Clases:", len(np.unique(y)))
    print("Muestras por clase:", muestras_por_clase)
    print("Valores:", int(X.min()), "a", int(X.max()))

    print(
        "Matrices distintas por clase:",
        f"minimo {min(unicas_por_clase)} / "
        f"maximo {max(unicas_por_clase)}"
    )

    if min(unicas_por_clase) < 10:
        print("ADVERTENCIA: poca diversidad en algunas clases.")


# ============================================================
# GENERAR IMAGENES DE INSPECCION
# ============================================================

def guardar_grilla(
    matrices,
    caracteres,
    rng,
    tipo,
    nombre_archivo,
    titulo
):

    fig, ejes = plt.subplots(6, 6, figsize=(12, 12))

    for indice, ax in enumerate(ejes.flat):

        original = matrices[indice]

        if tipo == "original":

            muestra = original.copy()

        elif tipo == "desplazamiento":

            muestra, _, _ = desplazar_controlado(original, rng)

        else:

            muestra = generar_variacion(original, rng)

        ax.imshow(
            muestra,
            cmap="binary",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        ax.set_title(caracteres[indice], fontsize=11)

        ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)

        ax.grid(which="minor", color="gray", linewidth=0.35)

        ax.tick_params(
            which="both",
            bottom=False,
            left=False,
            labelbottom=False,
            labelleft=False
        )

    fig.suptitle(titulo, fontsize=15)
    fig.tight_layout()

    ruta = RUTA_GRAFICAS / nombre_archivo

    fig.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Imagen guardada:", ruta)


def guardar_ejemplos(matrices, caracteres):

    rng = np.random.default_rng(SEMILLA + 999)

    guardar_grilla(
        matrices,
        caracteres,
        rng,
        "original",
        "ejemplos_originales_v2.png",
        "36 patrones originales de la EPROM"
    )

    guardar_grilla(
        matrices,
        caracteres,
        rng,
        "desplazamiento",
        "ejemplos_desplazados_v2.png",
        "Desplazamientos sin recortar caracteres"
    )

    guardar_grilla(
        matrices,
        caracteres,
        rng,
        "variacion",
        "ejemplos_variaciones_controladas_v2.png",
        "Variaciones controladas para la CNN"
    )


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    inicio = time.time()

    print("=" * 65)
    print("DATASET INTELIGENTE - VERSION CORREGIDA")
    print("=" * 65)

    RUTA_SALIDA.mkdir(parents=True, exist_ok=True)
    RUTA_GRAFICAS.mkdir(parents=True, exist_ok=True)

    matrices, etiquetas, caracteres, direcciones = cargar_patrones()

    rng_train = np.random.default_rng(SEMILLA)
    rng_val = np.random.default_rng(SEMILLA + 1)
    rng_test = np.random.default_rng(SEMILLA + 2)

    # ENTRENAMIENTO
    X_train, y_train = generar_conjunto(
        matrices,
        etiquetas,
        MUESTRAS_ENTRENAMIENTO,
        rng_train,
        "ENTRENAMIENTO",
        incluir_originales=True
    )

    # VALIDACION
    X_val, y_val = generar_conjunto(
        matrices,
        etiquetas,
        MUESTRAS_VALIDACION,
        rng_val,
        "VALIDACION"
    )

    # PRUEBA
    X_test, y_test = generar_conjunto(
        matrices,
        etiquetas,
        MUESTRAS_PRUEBA,
        rng_test,
        "PRUEBA"
    )

    # VERIFICACIONES
    verificar_conjunto(
        X_train, y_train,
        MUESTRAS_ENTRENAMIENTO,
        "ENTRENAMIENTO"
    )

    verificar_conjunto(
        X_val, y_val,
        MUESTRAS_VALIDACION,
        "VALIDACION"
    )

    verificar_conjunto(
        X_test, y_test,
        MUESTRAS_PRUEBA,
        "PRUEBA"
    )

    # GUARDAR DATASET EN UNA RUTA NUEVA.
    # No sobrescribe el dataset de la primera generacion.

    ruta_dataset = RUTA_SALIDA / "dataset_reconocimiento_v2.npz"

    np.savez_compressed(
        ruta_dataset,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    # METADATOS Y CORRESPONDENCIA DE CLASES.

    metadatos = {

        "version": "2.0",
        "origen": "EPROM num_mayus.bin",
        "numero_clases": 36,
        "dimension": [8, 8],
        "orden_bits": "MSB primero",

        "muestras_entrenamiento": int(len(X_train)),
        "muestras_validacion": int(len(X_val)),
        "muestras_prueba": int(len(X_test)),

        "total_muestras": int(
            len(X_train) + len(X_val) + len(X_test)
        ),

        "muestras_por_clase": {
            "entrenamiento": MUESTRAS_ENTRENAMIENTO,
            "validacion": MUESTRAS_VALIDACION,
            "prueba": MUESTRAS_PRUEBA
        },

        "semilla": SEMILLA,

        "transformaciones": {
            "desplazamiento_maximo": DESPLAZAMIENTO_MAXIMO,
            "desplazamiento_sin_recorte": True,
            "probabilidad_desplazamiento": PROBABILIDAD_DESPLAZAMIENTO,
            "probabilidad_cambio_pixel": PROBABILIDAD_CAMBIO_PIXEL,
            "maximo_pixeles_editados_por_muestra": 1,
            "originales_en_entrenamiento": True
        },

        "clases": [
            {
                "etiqueta": int(etiqueta),
                "caracter": caracter,
                "direccion_real": int(direccion)
            }
            for etiqueta, caracter, direccion
            in zip(etiquetas, caracteres, direcciones)
        ]
    }

    ruta_json = RUTA_SALIDA / "metadatos_dataset_v2.json"

    with open(ruta_json, "w", encoding="utf-8") as archivo:

        json.dump(
            metadatos,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    # IMAGENES DE INSPECCION.
    guardar_ejemplos(matrices, caracteres)

    duracion = time.time() - inicio

    print("\n" + "=" * 65)
    print("DATASET INTELIGENTE V2 GENERADO")
    print("=" * 65)

    print("Entrenamiento:", len(X_train))
    print("Validacion:", len(X_val))
    print("Prueba:", len(X_test))

    print(
        "Total:",
        len(X_train) + len(X_val) + len(X_test)
    )

    print(f"Tiempo: {duracion:.2f} segundos")

    print("\nDataset:", ruta_dataset)
    print("Metadatos:", ruta_json)

    print("\nETAPA 6 - DATASET CORREGIDO: COMPLETADA")


if __name__ == "__main__":
    main()
