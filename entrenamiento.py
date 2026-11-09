
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# =========================================
# CONFIGURACION
# =========================================

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset"
MODELOS = BASE / "modelos"
MODELOS.mkdir(exist_ok=True)

SEMILLA = 42
EPOCAS = 30
BATCH = 32

np.random.seed(SEMILLA)
tf.keras.utils.set_random_seed(SEMILLA)

# =========================================
# CARGAR DATASET
# =========================================

print("\nCARGANDO DATASET...")

df = pd.read_csv(DATASET / "caracteres_8x8.csv")

columnas = [f"bit_{i}" for i in range(1, 65)]

X = df[columnas].to_numpy(dtype=np.float32)
y = df["etiqueta"].to_numpy(dtype=np.int32)

assert X.shape[1] == 64
assert np.all((X == 0) | (X == 1))
assert len(np.unique(y)) == 62

X = X.reshape(-1, 8, 8, 1)

with open(DATASET / "etiquetas.json", encoding="utf-8") as f:
    etiquetas = json.load(f)

nombres = [etiquetas[str(i)] for i in range(62)]

print("Matrices:", len(X))
print("Clases:", len(nombres))
print("Forma de entrada:", X.shape[1:])

# =========================================
# DIVISION DE DATOS
# =========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=SEMILLA,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=SEMILLA,
    stratify=y_temp
)

print("\nDIVISION DEL DATASET")
print("Entrenamiento:", len(X_train))
print("Validacion:", len(X_val))
print("Prueba:", len(X_test))

# =========================================
# CONSTRUIR CNN
# =========================================

modelo = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(8, 8, 1)),

    tf.keras.layers.Conv2D(
        16, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dense(62, activation="softmax")
])

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nARQUITECTURA CNN")
modelo.summary()

# =========================================
# ENTRENAMIENTO
# =========================================

print("\nINICIANDO ENTRENAMIENTO...")

inicio = time.perf_counter()

historial = modelo.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCAS,
    batch_size=BATCH,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True
        )
    ],
    verbose=1
)

tiempo_entrenamiento = time.perf_counter() - inicio

# =========================================
# EVALUACION
# =========================================

perdida, precision = modelo.evaluate(
    X_test, y_test, verbose=0
)

probabilidades = modelo.predict(
    X_test, verbose=0
)

predicciones = np.argmax(probabilidades, axis=1)

print("\nRESULTADOS")
print(f"Precision de prueba: {precision * 100:.2f}%")
print(f"Perdida de prueba: {perdida:.4f}")
print(f"Tiempo de entrenamiento: {tiempo_entrenamiento:.2f} s")

print("\nREPORTE POR CARACTER")
print(classification_report(
    y_test,
    predicciones,
    labels=list(range(62)),
    target_names=nombres,
    zero_division=0
))

# =========================================
# TIEMPO DE INFERENCIA
# =========================================

muestra = X_test[:1]

# Calentamiento inicial
for _ in range(5):
    modelo(muestra, training=False)

inicio = time.perf_counter()

for _ in range(100):
    modelo(muestra, training=False)

tiempo_ms = (
    (time.perf_counter() - inicio) / 100
) * 1000

print(f"Inferencia promedio: {tiempo_ms:.3f} ms")

# =========================================
# GUARDAR MODELO Y METRICAS
# =========================================

modelo.save(MODELOS / "cnn_caracteres.keras")

metricas = {
    "precision_prueba": float(precision),
    "perdida_prueba": float(perdida),
    "tiempo_entrenamiento_s": tiempo_entrenamiento,
    "tiempo_inferencia_ms": tiempo_ms,
    "epocas_ejecutadas": len(historial.history["loss"])
}

with open(MODELOS / "metricas.json", "w") as f:
    json.dump(metricas, f, indent=2)

# =========================================
# GRAFICAS DE ENTRENAMIENTO
# =========================================

fig, ejes = plt.subplots(1, 2, figsize=(12, 4))

ejes[0].plot(
    historial.history["accuracy"],
    label="Entrenamiento"
)
ejes[0].plot(
    historial.history["val_accuracy"],
    label="Validacion"
)
ejes[0].set_title("Precision de la CNN")
ejes[0].set_xlabel("Epoca")
ejes[0].set_ylabel("Accuracy")
ejes[0].legend()
ejes[0].grid(True)

ejes[1].plot(
    historial.history["loss"],
    label="Entrenamiento"
)
ejes[1].plot(
    historial.history["val_loss"],
    label="Validacion"
)
ejes[1].set_title("Funcion de perdida")
ejes[1].set_xlabel("Epoca")
ejes[1].set_ylabel("Loss")
ejes[1].legend()
ejes[1].grid(True)

plt.tight_layout()
plt.savefig(
    MODELOS / "curvas_entrenamiento.png",
    dpi=150
)
plt.show()

# =========================================
# MATRIZ DE CONFUSION
# =========================================

fig, ax = plt.subplots(figsize=(17, 15))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predicciones,
    labels=list(range(62)),
    display_labels=nombres,
    include_values=False,
    cmap="Blues",
    ax=ax,
    xticks_rotation=90
)

ax.set_title("Matriz de confusion - CNN")
plt.tight_layout()

plt.savefig(
    MODELOS / "matriz_confusion.png",
    dpi=150
)
plt.show()

print("\nMODELO GUARDADO CORRECTAMENTE")
print(MODELOS / "cnn_caracteres.keras")
