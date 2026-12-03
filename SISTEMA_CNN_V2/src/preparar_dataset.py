
from pathlib import Path
import json
import time

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split


# =====================================================
# 1. CONFIGURACION
# =====================================================

RAIZ = Path(__file__).resolve().parents[1]

ARCHIVO_BIN = (
    RAIZ / "datos" / "simulados"
    / "simulado_1000000.bin"
)

CARPETA_SALIDA = RAIZ / "datos" / "procesados"

CARACTERES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

TAMANO_REGISTRO = 9
NUM_CLASES = 36

SEMILLA = 42

PORCENTAJE_PRUEBA = 0.15
PORCENTAJE_VALIDACION = 0.15

# Direcciones iniciales de los patrones
DIRECCION_INICIAL = 0x000

# Cada caracter ocupa 8 direcciones
SALTO_DIRECCION = 8

# Ultima direccion inicial valida
DIRECCION_FINAL = 0x118


# =====================================================
# 2. LEER Y VALIDAR ARCHIVO BIN
# =====================================================

def cargar_bin():

    print("\n" + "=" * 65)
    print("LECTURA DEL ARCHIVO BIN")
    print("=" * 65)

    if not ARCHIVO_BIN.exists():

        raise FileNotFoundError(
            f"No se encontro el archivo: {ARCHIVO_BIN}"
        )

    contenido = ARCHIVO_BIN.read_bytes()

    tamano = len(contenido)

    print("Archivo:", ARCHIVO_BIN.name)
    print("Tamano:", tamano, "bytes")

    if tamano % TAMANO_REGISTRO != 0:

        raise ValueError(
            "El archivo no tiene registros completos de 9 bytes"
        )

    cantidad = tamano // TAMANO_REGISTRO

    print("Registros encontrados:", cantidad)

    registros = np.frombuffer(
        contenido,
        dtype=np.uint8
    ).reshape(cantidad, TAMANO_REGISTRO)

    # -------------------------------------------------
    # Separar los primeros ocho bytes
    # -------------------------------------------------

    bytes_matrices = registros[:, :8]

    # -------------------------------------------------
    # Extraer el noveno byte
    # Contiene los seis bits significativos
    # de la direccion de memoria.
    # -------------------------------------------------

    direcciones_codificadas = (
        registros[:, 8].astype(np.uint16)
    )

    # -------------------------------------------------
    # Reconstruir la direccion original de 9 bits
    # Agregar tres ceros a la derecha
    # Equivale a multiplicar por ocho
    # -------------------------------------------------

    direcciones_reales = (
        direcciones_codificadas << 3
    )

    # -------------------------------------------------
    # Verificar que las direcciones correspondan
    # exactamente a los 36 patrones de la EPROM
    # -------------------------------------------------

    if np.any(
        direcciones_reales < DIRECCION_INICIAL
    ):

        raise ValueError(
            "Se encontraron direcciones menores al inicio de memoria"
        )

    if np.any(
        direcciones_reales > DIRECCION_FINAL
    ):

        raise ValueError(
            "Se encontraron direcciones fuera del rango de memoria"
        )

    if np.any(
        direcciones_reales % SALTO_DIRECCION != 0
    ):

        raise ValueError(
            "Se encontraron direcciones no alineadas"
        )

    # -------------------------------------------------
    # Convertir direccion en indice de clase
    # 0x000 -> 0
    # 0x008 -> 1
    # 0x050 -> 10 (A)
    # 0x118 -> 35 (Z)
    # -------------------------------------------------

    etiquetas = (
        direcciones_reales // SALTO_DIRECCION
    ).astype(np.uint8)

    if np.any(etiquetas >= NUM_CLASES):

        raise ValueError(
            "Se encontraron etiquetas fuera del rango 0-35"
        )

    # -------------------------------------------------
    # Mostrar ejemplos de conversion
    # -------------------------------------------------

    print("\nVERIFICACION DE DIRECCIONES")
    print("-" * 65)

    for i in range(min(10, cantidad)):

        print(
            f"Byte BIN: 0x{int(direcciones_codificadas[i]):02X} "
            f"| Direccion real: 0x{int(direcciones_reales[i]):03X} "
            f"| Clase: {int(etiquetas[i]):02d} "
            f"| Caracter: {CARACTERES[int(etiquetas[i])]}"
        )

    print("\nRegistros completos: 100%")
    print("Direcciones validas: 100%")
    print("Etiquetas validas: 100%")

    return (
        bytes_matrices,
        etiquetas,
        direcciones_codificadas,
        direcciones_reales
    )


# =====================================================
# 3. CONVERTIR BYTES A MATRICES 8x8
# =====================================================

def convertir_matrices(bytes_matrices):

    print("\n" + "=" * 65)
    print("CONVERSION A MATRICES 8x8")
    print("=" * 65)

    # Convertir cada byte en ocho bits
    # Se conserva el orden big-endian

    X = np.unpackbits(
        bytes_matrices,
        axis=1,
        bitorder="big"
    )

    cantidad = X.shape[0]

    # Convertir 64 bits en matrices 8x8
    # Se agrega un canal para TensorFlow

    X = X.reshape(
        cantidad, 8, 8, 1
    )

    X = X.astype(
        np.uint8,
        copy=False
    )

    print("Forma del conjunto:", X.shape)
    print("Tipo de datos:", X.dtype)
    print("Valores posibles:", np.unique(X))

    print("\nPrimera matriz:")

    print(X[0, :, :, 0])

    return X


# =====================================================
# 4. SEPARAR ENTRENAMIENTO, VALIDACION Y PRUEBA
# =====================================================

def separar_dataset(X, y):

    print("\n" + "=" * 65)
    print("SEPARACION DEL DATASET")
    print("=" * 65)

    indices = np.arange(len(y))

    # Primero separar el 15% para prueba

    indices_temporales, indices_prueba = (
        train_test_split(
            indices,
            test_size=PORCENTAJE_PRUEBA,
            random_state=SEMILLA,
            stratify=y
        )
    )

    # Separar el 15% del total para validacion

    proporcion_validacion = (
        PORCENTAJE_VALIDACION
        / (1 - PORCENTAJE_PRUEBA)
    )

    indices_entrenamiento, indices_validacion = (
        train_test_split(
            indices_temporales,
            test_size=proporcion_validacion,
            random_state=SEMILLA,
            stratify=y[indices_temporales]
        )
    )

    conjuntos = {

        "entrenamiento": indices_entrenamiento,

        "validacion": indices_validacion,

        "prueba": indices_prueba

    }

    for nombre, idx in conjuntos.items():

        print(
            f"{nombre.capitalize():15s}: "
            f"{len(idx):,} muestras "
            f"({len(idx)/len(y)*100:.2f}%)"
        )

    return conjuntos


# =====================================================
# 5. CALCULAR ESTADISTICAS
# =====================================================

def calcular_estadisticas(
    y,
    conjuntos,
    direcciones_codificadas,
    direcciones_reales
):

    print("\n" + "=" * 65)
    print("DISTRIBUCION DE LAS 36 CLASES")
    print("=" * 65)

    distribucion_total = np.bincount(
        y,
        minlength=NUM_CLASES
    )

    estadisticas = {

        "archivo_origen": ARCHIVO_BIN.name,

        "total_muestras": int(len(y)),

        "tamano_matriz": [8, 8, 1],

        "numero_clases": NUM_CLASES,

        "formato_registro": "9 bytes",

        "estructura": {
            "primeros_8_bytes": "Matriz 8x8",
            "noveno_byte": "Direccion codificada de 6 bits",
            "reconstruccion": "Desplazamiento izquierdo de 3 bits",
            "formula_direccion": "direccion_codificada * 8",
            "formula_etiqueta": "direccion_real / 8"
        },

        "direccion_codificada_minima": int(
            direcciones_codificadas.min()
        ),

        "direccion_codificada_maxima": int(
            direcciones_codificadas.max()
        ),

        "direccion_real_minima": int(
            direcciones_reales.min()
        ),

        "direccion_real_maxima": int(
            direcciones_reales.max()
        ),

        "semilla_separacion": SEMILLA,

        "distribucion": {},

        "conjuntos": {}

    }

    for i, caracter in enumerate(CARACTERES):

        cantidad = int(distribucion_total[i])

        porcentaje = cantidad / len(y) * 100

        estadisticas["distribucion"][caracter] = {

            "codigo": i,

            "direccion_memoria": hex(i * 8),

            "muestras": cantidad,

            "porcentaje": round(porcentaje, 4)

        }

        print(
            f"{caracter:>2} | "
            f"{cantidad:>9,} muestras | "
            f"{porcentaje:6.2f}%"
        )

    # Estadisticas de cada conjunto

    for nombre, indices in conjuntos.items():

        conteo = np.bincount(
            y[indices],
            minlength=NUM_CLASES
        )

        estadisticas["conjuntos"][nombre] = {

            "muestras": int(len(indices)),

            "distribucion": {

                caracter: int(conteo[i])

                for i, caracter in enumerate(CARACTERES)

            }

        }

    return estadisticas


# =====================================================
# 6. GENERAR GRAFICA
# =====================================================

def generar_grafica(estadisticas):

    print("\nGenerando grafica...")

    valores = [

        estadisticas["distribucion"][c]["muestras"]

        for c in CARACTERES

    ]

    plt.figure(figsize=(15, 6))

    plt.bar(
        list(CARACTERES),
        valores
    )

    plt.title(
        "Distribucion de clases del dataset"
    )

    plt.xlabel("Caracter")

    plt.ylabel("Cantidad de muestras")

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    ruta = (
        CARPETA_SALIDA
        / "distribucion_clases.png"
    )

    plt.savefig(
        ruta,
        dpi=200
    )

    plt.close()

    print("Grafica guardada:", ruta)


# =====================================================
# 7. GUARDAR DATASET
# =====================================================

def guardar_dataset(
    X,
    y,
    conjuntos,
    estadisticas,
    direcciones_codificadas,
    direcciones_reales
):

    print("\n" + "=" * 65)
    print("GUARDANDO DATASET")
    print("=" * 65)

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    # Matrices de entrada

    np.save(
        CARPETA_SALIDA / "X.npy",
        X
    )

    # Etiquetas numericas de 0 a 35

    np.save(
        CARPETA_SALIDA / "y.npy",
        y
    )

    # Guardar direcciones para trazabilidad

    np.save(
        CARPETA_SALIDA / "direcciones_codificadas.npy",
        direcciones_codificadas
    )

    np.save(
        CARPETA_SALIDA / "direcciones_reales.npy",
        direcciones_reales
    )

    # Guardar indices de cada conjunto

    np.save(
        CARPETA_SALIDA / "indices_entrenamiento.npy",
        conjuntos["entrenamiento"]
    )

    np.save(
        CARPETA_SALIDA / "indices_validacion.npy",
        conjuntos["validacion"]
    )

    np.save(
        CARPETA_SALIDA / "indices_prueba.npy",
        conjuntos["prueba"]
    )

    # Guardar estadisticas

    ruta_json = (
        CARPETA_SALIDA
        / "estadisticas_dataset.json"
    )

    with open(
        ruta_json,
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            estadisticas,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("Archivos guardados correctamente.")


# =====================================================
# 8. VERIFICACION FINAL
# =====================================================

def verificar_dataset(
    X,
    y,
    conjuntos,
    direcciones_codificadas,
    direcciones_reales
):

    print("\n" + "=" * 65)
    print("VERIFICACION FINAL")
    print("=" * 65)

    print("Forma de X:", X.shape)

    print("Forma de y:", y.shape)

    print("Tipo de X:", X.dtype)

    print("Tipo de y:", y.dtype)

    print("Valor minimo:", X.min())

    print("Valor maximo:", X.max())

    print("Clases encontradas:", len(np.unique(y)))

    # Verificar dimensiones

    assert X.shape[1:] == (8, 8, 1)

    assert len(X) == len(y)

    # Verificar valores binarios

    assert np.all(
        (X == 0) | (X == 1)
    )

    # Verificar las 36 clases

    assert len(np.unique(y)) == 36

    # Verificar conversion de direcciones

    assert np.array_equal(
        direcciones_reales,
        direcciones_codificadas.astype(np.uint16) * 8
    )

    assert np.array_equal(
        y,
        direcciones_reales // 8
    )

    # Verificar que las clases sean coherentes

    assert np.all(y < NUM_CLASES)

    # Verificar que no existan indices repetidos

    todos = np.concatenate(
        list(conjuntos.values())
    )

    assert len(np.unique(todos)) == len(todos)

    # Verificar que todos los registros
    # hayan sido asignados a un conjunto

    assert len(todos) == len(y)

    print("\nConversion de direcciones: CORRECTA")

    print("Correspondencia de etiquetas: CORRECTA")

    print("Separacion de conjuntos: CORRECTA")

    print("\nTodas las verificaciones fueron superadas.")


# =====================================================
# 9. PROGRAMA PRINCIPAL
# =====================================================

if __name__ == "__main__":

    inicio = time.perf_counter()

    print("=" * 65)

    print("PREPARACION DEL DATASET PARA LA CNN")

    print("=" * 65)

    # Crear carpeta de salida

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    # Leer los datos originales

    (
        bytes_matrices,
        y,
        direcciones_codificadas,
        direcciones_reales
    ) = cargar_bin()

    # Reconstruir matrices 8x8

    X = convertir_matrices(
        bytes_matrices
    )

    # Separar conjuntos

    conjuntos = separar_dataset(
        X,
        y
    )

    # Calcular estadisticas

    estadisticas = calcular_estadisticas(
        y,
        conjuntos,
        direcciones_codificadas,
        direcciones_reales
    )

    # Guardar archivos

    guardar_dataset(
        X,
        y,
        conjuntos,
        estadisticas,
        direcciones_codificadas,
        direcciones_reales
    )

    # Generar grafica

    generar_grafica(
        estadisticas
    )

    # Verificar resultados

    verificar_dataset(
        X,
        y,
        conjuntos,
        direcciones_codificadas,
        direcciones_reales
    )

    tiempo = time.perf_counter() - inicio

    print("\n" + "=" * 65)

    print("DATASET PREPARADO CORRECTAMENTE")

    print("=" * 65)

    print(f"Tiempo total: {tiempo:.2f} segundos")

    print("Ubicacion:", CARPETA_SALIDA)
