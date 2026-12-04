
import json
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

RUTA_DATASET = (
    BASE / "datos" / "reconocimiento" /
    "aumentados" / "dataset_reconocimiento_v2.npz"
)

RUTA_MEMORIA = BASE / "memoria" / "patrones.json"


def clave(matriz):
    return np.asarray(matriz, dtype=np.uint8).reshape(64).tobytes()


def analizar(nombre, X, y):

    por_clase = {i: set() for i in range(36)}
    etiquetas_por_matriz = {}

    for matriz, etiqueta in zip(X, y):

        k = clave(matriz)
        etiqueta = int(etiqueta)

        por_clase[etiqueta].add(k)

        if k not in etiquetas_por_matriz:
            etiquetas_por_matriz[k] = set()

        etiquetas_por_matriz[k].add(etiqueta)

    cantidades = [len(por_clase[i]) for i in range(36)]

    colisiones = sum(
        1 for etiquetas in etiquetas_por_matriz.values()
        if len(etiquetas) > 1
    )

    print(f"\n{nombre}")
    print("-" * 55)
    print("Muestras:", len(X))
    print("Matrices unicas:", len(etiquetas_por_matriz))
    print("Repeticiones:", len(X) - len(etiquetas_por_matriz))
    print("Minimo de matrices unicas por clase:", min(cantidades))
    print("Maximo de matrices unicas por clase:", max(cantidades))
    print("Matrices con etiquetas contradictorias:", colisiones)

    return set(etiquetas_por_matriz), por_clase


def main():

    print("=" * 65)
    print("DIAGNOSTICO DE DIVERSIDAD DEL DATASET V2")
    print("=" * 65)

    data = np.load(RUTA_DATASET)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    train, clases_train = analizar(
        "ENTRENAMIENTO", X_train, y_train
    )

    val, clases_val = analizar(
        "VALIDACION", X_val, y_val
    )

    test, clases_test = analizar(
        "PRUEBA", X_test, y_test
    )

    print("\n" + "=" * 65)
    print("DUPLICADOS ENTRE CONJUNTOS")
    print("=" * 65)

    print("Entrenamiento - Validacion:", len(train & val))
    print("Entrenamiento - Prueba:", len(train & test))
    print("Validacion - Prueba:", len(val & test))

    print("\n" + "=" * 65)
    print("VERIFICACION DE PATRONES ORIGINALES")
    print("=" * 65)

    with open(RUTA_MEMORIA, "r", encoding="utf-8") as f:
        memoria = json.load(f)

    originales = {}

    for p in memoria["patrones"]:
        originales[int(p["etiqueta"])] = clave(p["matriz"])

    for nombre, conjuntos in [
        ("ENTRENAMIENTO", clases_train),
        ("VALIDACION", clases_val),
        ("PRUEBA", clases_test)
    ]:

        encontrados = 0

        for clase, patron in originales.items():

            if patron in conjuntos[clase]:
                encontrados += 1

        print(f"{nombre}: {encontrados}/36 originales encontrados")

    print("\nDIAGNOSTICO COMPLETADO")


if __name__ == "__main__":
    main()
