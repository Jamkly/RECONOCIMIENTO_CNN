import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURACION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_MEMORIA = BASE_DIR / "memoria" / "patrones.json"

# Se guarda en una carpeta nueva para no sobrescribir V1 ni V2.
RUTA_SALIDA = BASE_DIR / "datos" / "reconocimiento" / "v3"
RUTA_GRAFICAS = BASE_DIR / "resultados" / "reconocimiento" / "v3"

SEMILLA = 20261203

# En V2 se generaban 1000 + 200 + 200 candidatos por clase.
# Ahora se generan juntos y se eliminan los duplicados antes de dividir.
CANDIDATOS_POR_CLASE = 1400

PROPORCION_ENTRENAMIENTO = 0.70
PROPORCION_VALIDACION = 0.15
PROPORCION_PRUEBA = 0.15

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

    # Ordenar por etiqueta para que la posicion 0..35 coincida
    # siempre con el indice de clase usado por las graficas y la CNN.
    orden = np.argsort(etiquetas)
    matrices = [matrices[i] for i in orden]
    etiquetas = [etiquetas[i] for i in orden]
    caracteres = [caracteres[i] for i in orden]
    direcciones = [direcciones[i] for i in orden]

    # Comprobar que los 36 patrones originales sean diferentes.
    claves_originales = [m.tobytes() for m in matrices]

    if len(set(claves_originales)) != 36:
        raise ValueError(
            "Hay patrones originales identicos entre clases. "
            "Revisar memoria/patrones.json antes de continuar."
        )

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
                            if (
                                matriz[ny, nx] == 1
                                and not visitados[ny, nx]
                            ):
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
# GENERAR UN UNICO BANCO DE VARIACIONES
# ============================================================

def generar_banco_unico(matrices, etiquetas):
    """
    Genera todas las variaciones en un unico banco.

    Todavia no separa entrenamiento, validacion y prueba.
    La separacion se realiza despues de eliminar duplicados
    y resolver las matrices con etiquetas contradictorias.
    """

    print("\n" + "=" * 65)
    print("GENERACION DEL BANCO UNICO DE MATRICES")
    print("=" * 65)

    bancos = {}

    for indice, (matriz, etiqueta) in enumerate(zip(matrices, etiquetas)):
        etiqueta = int(etiqueta)

        # Diccionario: bytes de la matriz -> matriz.
        unicas = {matriz.tobytes(): matriz.copy()}

        rng = np.random.default_rng(SEMILLA + etiqueta * 1009)

        for _ in range(CANDIDATOS_POR_CLASE - 1):
            variacion = generar_variacion(matriz, rng)
            clave = variacion.tobytes()

            if clave not in unicas:
                unicas[clave] = variacion

        bancos[etiqueta] = unicas

        print(
            f"Clase {etiqueta:2d}: "
            f"{len(unicas):4d} matrices unicas "
            f"de {CANDIDATOS_POR_CLASE} candidatos"
        )

    return bancos


# ============================================================
# ELIMINAR MATRICES CON ETIQUETAS CONTRADICTORIAS
# ============================================================

def depurar_colisiones(bancos, matrices, etiquetas, caracteres):
    """
    Si una matriz generada aparece asociada a varias clases,
    se elimina de todas ellas.

    Excepcion:
    Si coincide con un patron original, se conserva para su
    clase original y se elimina de las otras clases.
    """

    propietarios = defaultdict(set)

    for etiqueta, banco in bancos.items():
        for clave in banco:
            propietarios[clave].add(etiqueta)

    originales_por_clave = {}

    for matriz, etiqueta, caracter in zip(matrices, etiquetas, caracteres):
        clave = matriz.tobytes()
        etiqueta = int(etiqueta)

        if clave in originales_por_clave:
            raise ValueError(
                "Dos patrones originales son identicos. "
                "No se puede asignar una etiqueta unica."
            )

        originales_por_clave[clave] = (etiqueta, caracter)

    ambiguas_descartadas = 0
    conflictos_con_original = 0
    variantes_eliminadas = 0

    for clave, clases in propietarios.items():
        if len(clases) <= 1:
            continue

        if clave in originales_por_clave:
            # El patron EPROM original tiene prioridad.
            etiqueta_original, _ = originales_por_clave[clave]

            for etiqueta in list(clases):
                if etiqueta != etiqueta_original:
                    if clave in bancos[etiqueta]:
                        del bancos[etiqueta][clave]
                        variantes_eliminadas += 1

            conflictos_con_original += 1

        else:
            # La misma matriz artificial representa varias clases.
            ambiguas_descartadas += 1

            for etiqueta in list(clases):
                if clave in bancos[etiqueta]:
                    del bancos[etiqueta][clave]
                    variantes_eliminadas += 1

    print("\n" + "=" * 65)
    print("DEPURACION DE MATRICES")
    print("=" * 65)
    print("Matrices ambiguas descartadas:", ambiguas_descartadas)
    print("Conflictos con patrones originales:", conflictos_con_original)
    print("Variantes eliminadas:", variantes_eliminadas)

    for etiqueta in sorted(bancos):
        if len(bancos[etiqueta]) < 3:
            raise ValueError(
                f"La clase {etiqueta} tiene menos de 3 matrices unicas "
                "despues de depurar. Se necesitan mas variaciones."
            )

    return {
        "ambiguas_descartadas": ambiguas_descartadas,
        "conflictos_con_original": conflictos_con_original,
        "variantes_eliminadas": variantes_eliminadas
    }


# ============================================================
# SEPARAR MATRICES UNICAS POR CLASE
# ============================================================

def separar_conjuntos(
    bancos,
    matrices_originales,
    etiquetas,
    rng
):
    """
    Divide las matrices unicas de cada clase.

    Los patrones originales se reservan exclusivamente
    para entrenamiento.
    """

    datos = {
        "train": [],
        "val": [],
        "test": []
    }

    conteos = {}

    for matriz_original, etiqueta in zip(matrices_originales, etiquetas):
        etiqueta = int(etiqueta)
        banco = bancos[etiqueta]

        clave_original = matriz_original.tobytes()

        if clave_original not in banco:
            raise RuntimeError(
                f"El patron original de la clase {etiqueta} no esta disponible."
            )

        original = banco[clave_original]

        otras_matrices = [
            matriz
            for clave, matriz in banco.items()
            if clave != clave_original
        ]

        rng.shuffle(otras_matrices)

        total = 1 + len(otras_matrices)

        n_train = max(
            1,
            int(np.floor(total * PROPORCION_ENTRENAMIENTO))
        )

        n_val = max(
            1,
            int(np.floor(total * PROPORCION_VALIDACION))
        )

        n_test = total - n_train - n_val

        # Garantizar al menos una muestra por conjunto.
        while n_test < 1:
            if n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise ValueError(
                    f"No hay suficientes matrices para la clase {etiqueta}."
                )

            n_test = total - n_train - n_val

        # El original siempre queda en entrenamiento.
        datos["train"].append((original.copy(), etiqueta))

        restantes_train = n_train - 1

        for matriz in otras_matrices[:restantes_train]:
            datos["train"].append((matriz.copy(), etiqueta))

        inicio_val = restantes_train
        fin_val = inicio_val + n_val

        for matriz in otras_matrices[inicio_val:fin_val]:
            datos["val"].append((matriz.copy(), etiqueta))

        for matriz in otras_matrices[fin_val:]:
            datos["test"].append((matriz.copy(), etiqueta))

        conteos[etiqueta] = {
            "total_unicas": total,
            "entrenamiento": n_train,
            "validacion": n_val,
            "prueba": n_test
        }

    return datos, conteos


# ============================================================
# CONVERTIR LISTAS A ARRAYS
# ============================================================

def empaquetar_conjunto(muestras, rng):
    if not muestras:
        raise ValueError("Se intento guardar un conjunto vacio.")

    X = np.stack([matriz for matriz, _ in muestras]).astype(np.uint8)
    y = np.asarray([etiqueta for _, etiqueta in muestras], dtype=np.uint8)

    orden = rng.permutation(len(y))

    X = X[orden]
    y = y[orden]

    X = X.reshape(-1, 8, 8, 1)

    return X, y


# ============================================================
# VERIFICACIONES DEL DATASET
# ============================================================

def verificar_conjunto(X, y, nombre):
    if X.ndim != 4 or X.shape[1:] != (8, 8, 1):
        raise ValueError(f"Dimension incorrecta en {nombre}: {X.shape}")

    if len(X) != len(y):
        raise ValueError(f"X e y tienen longitudes diferentes en {nombre}.")

    if not np.isin(X, [0, 1]).all():
        raise ValueError(f"Se encontraron valores no binarios en {nombre}.")

    if set(np.unique(y).tolist()) != set(range(36)):
        raise ValueError(f"No estan presentes las 36 clases en {nombre}.")

    claves = [matriz.tobytes() for matriz in X.reshape(-1, 64)]

    if len(claves) != len(set(claves)):
        raise ValueError(f"Hay matrices duplicadas dentro de {nombre}.")

    conteos = np.bincount(y, minlength=36)

    print(f"\n{nombre}")
    print("-" * 65)
    print("Muestras:", len(X))
    print("Matrices unicas:", len(set(claves)))
    print("Minimo por clase:", int(conteos.min()))
    print("Maximo por clase:", int(conteos.max()))
    print("Valores:", int(X.min()), "a", int(X.max()))

    return set(claves), conteos


def verificar_separacion(
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    matrices_originales, etiquetas
):
    print("\n" + "=" * 65)
    print("VERIFICACION DE SEPARACION Y ETIQUETAS")
    print("=" * 65)

    claves_train, conteos_train = verificar_conjunto(
        X_train, y_train, "ENTRENAMIENTO"
    )

    claves_val, conteos_val = verificar_conjunto(
        X_val, y_val, "VALIDACION"
    )

    claves_test, conteos_test = verificar_conjunto(
        X_test, y_test, "PRUEBA"
    )

    inter_train_val = claves_train & claves_val
    inter_train_test = claves_train & claves_test
    inter_val_test = claves_val & claves_test

    print("\nDUPLICADOS ENTRE CONJUNTOS")
    print("-" * 65)
    print("Entrenamiento - Validacion:", len(inter_train_val))
    print("Entrenamiento - Prueba:", len(inter_train_test))
    print("Validacion - Prueba:", len(inter_val_test))

    if inter_train_val or inter_train_test or inter_val_test:
        raise ValueError(
            "Se encontraron matrices repetidas entre conjuntos."
        )

    # Comprobar que los originales esten solamente en entrenamiento.
    matrices_train_por_clase = {
        etiqueta: {
            matriz.tobytes()
            for matriz, y_real in zip(
                X_train.reshape(-1, 8, 8), y_train
            )
            if int(y_real) == int(etiqueta)
        }
        for etiqueta in range(36)
    }

    claves_val_test = claves_val | claves_test

    for matriz_original, etiqueta in zip(matrices_originales, etiquetas):
        clave = matriz_original.tobytes()
        etiqueta = int(etiqueta)

        if clave not in matrices_train_por_clase[etiqueta]:
            raise ValueError(
                f"El original de la clase {etiqueta} no esta en entrenamiento."
            )

        if clave in claves_val_test:
            raise ValueError(
                f"El original de la clase {etiqueta} aparece en validacion o prueba."
            )

    # Verificar que una matriz no tenga etiquetas diferentes.
    etiquetas_por_matriz = {}

    for X, y in (
        (X_train, y_train),
        (X_val, y_val),
        (X_test, y_test)
    ):
        for matriz, etiqueta in zip(X.reshape(-1, 8, 8), y):
            clave = matriz.tobytes()
            etiqueta = int(etiqueta)

            if clave in etiquetas_por_matriz:
                if etiquetas_por_matriz[clave] != etiqueta:
                    raise ValueError(
                        "Se encontro una matriz con etiquetas contradictorias."
                    )
            else:
                etiquetas_por_matriz[clave] = etiqueta

    print("\nOriginales en entrenamiento: 36/36")
    print("Originales en validacion: 0/36")
    print("Originales en prueba: 0/36")
    print("Matrices con etiquetas contradictorias: 0")
    print("Duplicados entre conjuntos: 0")
    print("Separacion: CORRECTA")

    return conteos_train, conteos_val, conteos_test


# ============================================================
# GRAFICAS DE INSPECCION
# ============================================================

def guardar_grilla_originales(matrices, caracteres):
    fig, ejes = plt.subplots(6, 6, figsize=(12, 12))

    for indice, ax in enumerate(ejes.flat):
        ax.imshow(
            matrices[indice],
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

    fig.suptitle("36 patrones originales de la EPROM", fontsize=15)
    fig.tight_layout()

    ruta = RUTA_GRAFICAS / "patrones_originales_v3.png"
    fig.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Imagen guardada:", ruta)


def guardar_grilla_conjunto(X, y, caracteres, nombre_archivo, titulo, rng):
    fig, ejes = plt.subplots(6, 6, figsize=(12, 12))

    for etiqueta, ax in enumerate(ejes.flat):
        indices = np.flatnonzero(y == etiqueta)

        if len(indices) == 0:
            raise ValueError(
                f"No hay muestras de la clase {etiqueta} para la grafica."
            )

        indice = int(rng.choice(indices))
        matriz = X[indice].reshape(8, 8)

        ax.imshow(
            matriz,
            cmap="binary",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        ax.set_title(caracteres[etiqueta], fontsize=11)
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


def guardar_distribucion(conteos_train, conteos_val, conteos_test, caracteres):
    posiciones = np.arange(36)
    ancho = 0.25

    fig, ax = plt.subplots(figsize=(16, 7))

    ax.bar(
        posiciones - ancho,
        conteos_train,
        ancho,
        label="Entrenamiento"
    )

    ax.bar(
        posiciones,
        conteos_val,
        ancho,
        label="Validacion"
    )

    ax.bar(
        posiciones + ancho,
        conteos_test,
        ancho,
        label="Prueba"
    )

    ax.set_title("Distribucion de matrices unicas por clase - Dataset V3")
    ax.set_xlabel("Caracter")
    ax.set_ylabel("Cantidad de matrices")
    ax.set_xticks(posiciones)
    ax.set_xticklabels(caracteres)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    ruta = RUTA_GRAFICAS / "distribucion_clases_v3.png"
    fig.savefig(ruta, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("Imagen guardada:", ruta)


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():
    inicio = time.time()

    print("=" * 65)
    print("DATASET INTELIGENTE V3 - SIN DUPLICADOS ENTRE CONJUNTOS")
    print("=" * 65)

    RUTA_SALIDA.mkdir(parents=True, exist_ok=True)
    RUTA_GRAFICAS.mkdir(parents=True, exist_ok=True)

    matrices, etiquetas, caracteres, direcciones = cargar_patrones()

    # 1. Generar un solo banco de variaciones.
    bancos = generar_banco_unico(matrices, etiquetas)

    # 2. Eliminar matrices ambiguas antes de separar los conjuntos.
    estadisticas_dep = depurar_colisiones(
        bancos,
        matrices,
        etiquetas,
        caracteres
    )

    # 3. Separar matrices unicas por clase.
    rng_split = np.random.default_rng(SEMILLA + 5000)

    datos, conteos = separar_conjuntos(
        bancos,
        matrices,
        etiquetas,
        rng_split
    )

    # 4. Empaquetar y mezclar cada conjunto.
    rng_pack = np.random.default_rng(SEMILLA + 6000)

    X_train, y_train = empaquetar_conjunto(datos["train"], rng_pack)
    X_val, y_val = empaquetar_conjunto(datos["val"], rng_pack)
    X_test, y_test = empaquetar_conjunto(datos["test"], rng_pack)

    # 5. Verificar duplicados, etiquetas y patrones originales.
    conteos_train, conteos_val, conteos_test = verificar_separacion(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test,
        matrices, etiquetas
    )

    # 6. Calcular pesos de clase para el futuro entrenamiento.
    total_train = int(len(y_train))

    pesos_clase = {
        str(clase): float(
            total_train / (36 * int(conteos_train[clase]))
        )
        for clase in range(36)
    }

    # 7. Guardar dataset.
    ruta_dataset = RUTA_SALIDA / "dataset_reconocimiento_v3.npz"

    np.savez_compressed(
        ruta_dataset,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    # 8. Guardar metadatos y correspondencia de clases.
    clases_metadata = []

    for etiqueta, caracter, direccion in zip(
        etiquetas, caracteres, direcciones
    ):
        clase = int(etiqueta)

        clases_metadata.append({
            "etiqueta": clase,
            "caracter": caracter,
            "direccion_real": int(direccion),
            "muestras_entrenamiento": int(conteos_train[clase]),
            "muestras_validacion": int(conteos_val[clase]),
            "muestras_prueba": int(conteos_test[clase]),
            "matrices_unicas_totales": int(
                conteos[clase]["total_unicas"]
            )
        })

    metadatos = {
        "version": "3.0",
        "origen": "EPROM num_mayus.bin",
        "numero_clases": 36,
        "dimension": [8, 8],
        "orden_bits": "MSB primero",

        "metodo": (
            "Generacion de un banco unico, eliminacion de duplicados "
            "y matrices ambiguas, y division posterior por clase."
        ),

        "muestras_candidatas_por_clase": CANDIDATOS_POR_CLASE,

        "muestras_entrenamiento": int(len(X_train)),
        "muestras_validacion": int(len(X_val)),
        "muestras_prueba": int(len(X_test)),

        "total_muestras_unicas": int(
            len(X_train) + len(X_val) + len(X_test)
        ),

        "proporciones_objetivo": {
            "entrenamiento": PROPORCION_ENTRENAMIENTO,
            "validacion": PROPORCION_VALIDACION,
            "prueba": PROPORCION_PRUEBA
        },

        "semilla": SEMILLA,

        "transformaciones": {
            "desplazamiento_maximo": DESPLAZAMIENTO_MAXIMO,
            "desplazamiento_sin_recorte": True,
            "probabilidad_desplazamiento": PROBABILIDAD_DESPLAZAMIENTO,
            "probabilidad_cambio_pixel": PROBABILIDAD_CAMBIO_PIXEL,
            "maximo_pixeles_editados_por_muestra": 1
        },

        "depuracion": estadisticas_dep,

        "duplicados_entre_conjuntos": {
            "entrenamiento_validacion": 0,
            "entrenamiento_prueba": 0,
            "validacion_prueba": 0
        },

        "originales": {
            "incluidos_en_entrenamiento": 36,
            "incluidos_en_validacion": 0,
            "incluidos_en_prueba": 0
        },

        "pesos_clase_entrenamiento": pesos_clase,
        "clases": clases_metadata
    }

    ruta_json = RUTA_SALIDA / "metadatos_dataset_v3.json"

    with open(ruta_json, "w", encoding="utf-8") as archivo:
        json.dump(
            metadatos,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    # 9. Guardar graficas de inspeccion.
    rng_graficas = np.random.default_rng(SEMILLA + 7000)

    guardar_grilla_originales(matrices, caracteres)

    guardar_grilla_conjunto(
        X_train,
        y_train,
        caracteres,
        "ejemplos_entrenamiento_v3.png",
        "Ejemplos unicos de entrenamiento - V3",
        rng_graficas
    )

    guardar_grilla_conjunto(
        X_val,
        y_val,
        caracteres,
        "ejemplos_validacion_v3.png",
        "Ejemplos unicos de validacion - V3",
        rng_graficas
    )

    guardar_grilla_conjunto(
        X_test,
        y_test,
        caracteres,
        "ejemplos_prueba_v3.png",
        "Ejemplos unicos de prueba - V3",
        rng_graficas
    )

    guardar_distribucion(
        conteos_train,
        conteos_val,
        conteos_test,
        caracteres
    )

    duracion = time.time() - inicio

    print("\n" + "=" * 65)
    print("DATASET INTELIGENTE V3 GENERADO CORRECTAMENTE")
    print("=" * 65)

    print("Entrenamiento:", len(X_train))
    print("Validacion:", len(X_val))
    print("Prueba:", len(X_test))
    print(
        "Total de matrices unicas:",
        len(X_train) + len(X_val) + len(X_test)
    )

    print("\nDistribucion por clase:")
    print("Clase | Caracter | Train | Val | Prueba")

    for clase, caracter in enumerate(caracteres):
        print(
            f"{clase:5d} | {caracter:^8} | "
            f"{conteos_train[clase]:5d} | "
            f"{conteos_val[clase]:3d} | "
            f"{conteos_test[clase]:6d}"
        )

    print(f"\nTiempo total: {duracion:.2f} segundos")
    print("\nDataset:", ruta_dataset)
    print("Metadatos:", ruta_json)

    print("\nETAPA 6 - DATASET V3: COMPLETADA")


if __name__ == "__main__":
    main()
