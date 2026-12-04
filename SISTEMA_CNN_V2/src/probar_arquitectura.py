"""Prueba de compatibilidad del dataset V3 con las CNN candidatas.

Comprueba datos, dimensiones, salida Softmax y suma de probabilidades.
No entrena ni modifica los modelos o el dataset.
"""

from pathlib import Path
import json
import numpy as np

from modelo_cnn import crear_modelo, NUM_CLASSES, IMG_SHAPE, CLASS_NAMES

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "datos" / "reconocimiento" / "v3" / "dataset_reconocimiento_v3.npz"
OUTPUT_DIR = ROOT / "resultados" / "reconocimiento" / "v3" / "etapa7"


def validar_dataset(data):
    requeridas = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
    faltantes = [k for k in requeridas if k not in data.files]
    if faltantes:
        raise ValueError(f"Faltan arrays en el NPZ: {faltantes}")

    for split in ("train", "val", "test"):
        X = data[f"X_{split}"]
        y = data[f"y_{split}"]
        if X.ndim != 4 or X.shape[1:] != IMG_SHAPE:
            raise ValueError(f"X_{split} tiene forma incorrecta: {X.shape}")
        if y.ndim != 1 or len(X) != len(y):
            raise ValueError(f"Dimensiones incompatibles en {split}: X={X.shape}, y={y.shape}")
        if not np.isin(X, [0, 1]).all():
            raise ValueError(f"X_{split} contiene valores distintos de 0 y 1")
        if y.min() < 0 or y.max() >= NUM_CLASSES:
            raise ValueError(f"y_{split} contiene etiquetas fuera del rango 0..35")
        if len(np.unique(y)) != NUM_CLASSES:
            raise ValueError(f"y_{split} no contiene las 36 clases")


def main():
    print("=" * 66)
    print("PRUEBA DE ARQUITECTURAS CNN - ETAPA 7")
    print("=" * 66)
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {DATASET_PATH}")

    data = np.load(DATASET_PATH, allow_pickle=False)
    validar_dataset(data)
    print("Dataset V3: CORRECTO")
    for split in ("train", "val", "test"):
        print(f"  {split:5}: X={data[f'X_{split}'].shape}, y={data[f'y_{split}'].shape}")

    # Los píxeles ya son 0/1: convertir a float32, sin dividir entre 255.
    muestra = data["X_test"][:8].astype(np.float32)
    if len(muestra) == 0:
        raise ValueError("El conjunto de prueba está vacío")

    resultados = {}
    for nombre in ("compacta", "profunda"):
        print("\n" + "-" * 66)
        print(f"ARQUITECTURA: {nombre.upper()}")
        modelo = crear_modelo(nombre)
        salida = modelo(muestra, training=False).numpy()

        forma_correcta = salida.shape == (len(muestra), NUM_CLASSES)
        sumas_correctas = np.allclose(salida.sum(axis=1), 1.0, atol=1e-5)
        valores_validos = np.isfinite(salida).all() and (salida >= 0).all()
        if not (forma_correcta and sumas_correctas and valores_validos):
            raise RuntimeError(f"La salida de la CNN {nombre} no superó las verificaciones")

        parametros = int(modelo.count_params())
        print(f"Entrada:                 {IMG_SHAPE}")
        print(f"Salida:                  {salida.shape}")
        print(f"Parámetros totales:      {parametros:,}")
        print(f"Suma Softmax por fila:   {salida.sum(axis=1).round(6).tolist()}")
        print("Verificación de salida:  CORRECTA")

        resultados[nombre] = {
            "entrada": list(IMG_SHAPE),
            "salida": [int(v) for v in salida.shape],
            "parametros": parametros,
            "softmax_sumas": [float(v) for v in salida.sum(axis=1)],
            "verificacion": "CORRECTA",
            "clases": CLASS_NAMES,
        }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    informe = OUTPUT_DIR / "prueba_arquitecturas_v3.json"
    informe.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 66)
    print("AMBAS ARQUITECTURAS SUPERARON LAS PRUEBAS")
    print(f"Informe: {informe}")
    print("No se realizó entrenamiento.")
    print("=" * 66)


if __name__ == "__main__":
    main()
