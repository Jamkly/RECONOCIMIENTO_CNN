
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


# ============================================================
# CONFIGURACION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RUTA_MEMORIA = BASE_DIR / "memoria" / "patrones.json"

RUTA_MODELOS = BASE_DIR / "modelos" / "v3"

MODELOS = {
    "COMPACTA": RUTA_MODELOS / "cnn_compacta_v3.keras",
    "PROFUNDA": RUTA_MODELOS / "cnn_profunda_v3.keras"
}


# ============================================================
# CARGAR CORRESPONDENCIA EPROM
# ============================================================

def cargar_memoria():

    with open(RUTA_MEMORIA, "r", encoding="utf-8") as f:
        datos = json.load(f)

    patrones = datos["patrones"]

    if len(patrones) != 36:
        raise ValueError("Se esperaban 36 patrones.")

    clases = {}

    for patron in patrones:

        etiqueta = int(patron["etiqueta"])

        clases[etiqueta] = {
            "caracter": patron["caracter"],
            "direccion": int(patron["direccion_real"]),
            "matriz": np.asarray(
                patron["matriz"], dtype=np.uint8
            )
        }

    return clases


# ============================================================
# CARGAR MODELOS
# ============================================================

def cargar_modelos():

    modelos = {}

    for nombre, ruta in MODELOS.items():

        if not ruta.exists():
            raise FileNotFoundError(ruta)

        print("Cargando modelo:", nombre)

        modelos[nombre] = tf.keras.models.load_model(
            ruta,
            compile=False
        )

    return modelos


# ============================================================
# INTRODUCIR MATRIZ MANUALMENTE
# ============================================================

def introducir_matriz():

    print("\nINTRODUZCA SU MATRIZ 8x8")
    print("Utilice solamente 0 y 1.")
    print("Una fila por linea.\n")

    filas = []

    for i in range(8):

        while True:

            fila = input(
                f"Fila {i+1}: "
            ).strip().replace(" ", "")

            if len(fila) == 8 and all(
                bit in "01" for bit in fila
            ):
                filas.append([
                    int(bit) for bit in fila
                ])
                break

            print("Error: introduzca exactamente 8 bits.")

    matriz = np.asarray(
        filas, dtype=np.float32
    )

    return matriz


# ============================================================
# MOSTRAR MATRIZ
# ============================================================

def mostrar_matriz(matriz):

    print("\nMATRIZ INTRODUCIDA:")

    for fila in matriz:

        print(" ".join(
            str(int(bit)) for bit in fila
        ))


# ============================================================
# RECONOCIMIENTO
# ============================================================

def reconocer(matriz, modelos, clases):

    X = matriz.reshape(
        1, 8, 8, 1
    ).astype(np.float32)

    resultados = {}

    for nombre, modelo in modelos.items():

        probabilidades = modelo.predict(
            X, verbose=0
        )[0]

        mejores = np.argsort(
            probabilidades
        )[-3:][::-1]

        resultados[nombre] = int(mejores[0])

        print("\n" + "=" * 55)
        print("RESULTADO CNN:", nombre)
        print("=" * 55)

        print("\nTOP 3 PREDICCIONES")

        for posicion, indice in enumerate(mejores, 1):

            informacion = clases[int(indice)]

            caracter = informacion["caracter"]

            direccion = informacion["direccion"]

            confianza = probabilidades[indice] * 100

            print(
                f"{posicion}. Caracter: {caracter} "
                f"| Direccion EPROM: {direccion} "
                f"(0x{direccion:X}) "
                f"| Confianza: {confianza:.4f}%"
            )

    # --------------------------------------------------------
    # COMPARAR AMBAS CNN
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("COMPARACION DE ARQUITECTURAS")
    print("=" * 55)

    compacta = resultados["COMPACTA"]
    profunda = resultados["PROFUNDA"]

    if compacta == profunda:

        print("AMBAS CNN COINCIDEN.")

        print(
            "Caracter reconocido:",
            clases[profunda]["caracter"]
        )

        print(
            "Direccion EPROM:",
            clases[profunda]["direccion"]
        )

    else:

        print("ADVERTENCIA: LAS CNN NO COINCIDEN.")

        print(
            "Compacta:",
            clases[compacta]["caracter"]
        )

        print(
            "Profunda:",
            clases[profunda]["caracter"]
        )

        print(
            "Se recomienda revisar la matriz."
        )


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main():

    print("=" * 60)
    print("SISTEMA DE RECONOCIMIENTO CNN V3")
    print("=" * 60)

    clases = cargar_memoria()

    modelos = cargar_modelos()

    print("\nSistema preparado.")

    while True:

        matriz = introducir_matriz()

        mostrar_matriz(matriz)

        reconocer(matriz, modelos, clases)

        continuar = input(
            "\nDesea reconocer otra matriz? (s/n): "
        ).strip().lower()

        if continuar != "s":
            break

    print("\nFINALIZANDO SISTEMA.")


if __name__ == "__main__":
    main()
