
import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)

# ============================================================
# CONFIGURACION GENERAL
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "datos", "procesados")
MODEL_DIR = os.path.join(BASE_DIR, "modelos")
RESULT_DIR = os.path.join(BASE_DIR, "resultados")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

RANDOM_SEED = 42
BATCH_SIZE = 256
EPOCHS = 30

tf.keras.utils.set_random_seed(RANDOM_SEED)

# Orden de las 36 clases de la memoria EPROM
CARACTERES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASES = len(CARACTERES)

print("=" * 65)
print("ENTRENAMIENTO DE RED NEURONAL CONVOLUCIONAL")
print("=" * 65)

print("TensorFlow:", tf.__version__)
print("Clases:", NUM_CLASES)
print("Batch size:", BATCH_SIZE)
print("Epocas maximas:", EPOCHS)


# ============================================================
# 1. CARGAR DATASET
# ============================================================

print("\n1. CARGANDO DATASET")

X = np.load(
    os.path.join(DATA_DIR, "X.npy"),
    mmap_mode="r"
)

y = np.load(
    os.path.join(DATA_DIR, "y.npy")
)

print("Forma de X:", X.shape)
print("Forma de y:", y.shape)
print("Tipo de X:", X.dtype)
print("Tipo de y:", y.dtype)

if X.shape[1:] != (8, 8, 1):
    raise ValueError("Las matrices deben tener dimensiones 8x8x1")

if len(X) != len(y):
    raise ValueError("X e y tienen cantidades diferentes de muestras")

if not np.all(np.isin(y, np.arange(NUM_CLASES))):
    raise ValueError("Se encontraron etiquetas fuera del rango 0-35")


# ============================================================
# 2. CARGAR INDICES DE SEPARACION
# ============================================================

print("\n2. CARGANDO INDICES")

idx_train = np.load(
    os.path.join(DATA_DIR, "indices_entrenamiento.npy")
)

idx_val = np.load(
    os.path.join(DATA_DIR, "indices_validacion.npy")
)

idx_test = np.load(
    os.path.join(DATA_DIR, "indices_prueba.npy")
)

print("Entrenamiento:", len(idx_train))
print("Validacion:", len(idx_val))
print("Prueba:", len(idx_test))

# Comprobar que no existan indices repetidos entre conjuntos
if (
    np.intersect1d(idx_train, idx_val).size > 0
    or np.intersect1d(idx_train, idx_test).size > 0
    or np.intersect1d(idx_val, idx_test).size > 0
):
    raise ValueError("Hay indices repetidos entre los conjuntos")

if len(idx_train) + len(idx_val) + len(idx_test) != len(X):
    raise ValueError("La separacion no contiene todas las muestras")

if np.any(idx_train >= len(X)) or np.any(idx_val >= len(X)) or np.any(idx_test >= len(X)):
    raise ValueError("Hay indices fuera del dataset")


# ============================================================
# 3. PREPARAR MATRICES
# ============================================================

print("\n3. PREPARANDO MATRICES")

# Normalizacion: valores binarios 0 y 1
X_train = np.asarray(X[idx_train], dtype=np.float32)
X_val = np.asarray(X[idx_val], dtype=np.float32)
X_test = np.asarray(X[idx_test], dtype=np.float32)

y_train = y[idx_train].astype(np.int32)
y_val = y[idx_val].astype(np.int32)
y_test = y[idx_test].astype(np.int32)

print("X_train:", X_train.shape)
print("X_val:", X_val.shape)
print("X_test:", X_test.shape)

print("Valores de entrada:", np.unique(X_train))


# ============================================================
# 4. CALCULAR PESOS DE CLASES
# ============================================================

print("\n4. CALCULANDO PESOS DE CLASES")

clases_presentes = np.unique(y_train)

pesos = compute_class_weight(
    class_weight="balanced",
    classes=clases_presentes,
    y=y_train
)

class_weights = {
    int(clase): float(peso)
    for clase, peso in zip(clases_presentes, pesos)
}

print("\nPESOS CALCULADOS")
print("-" * 50)

for clase in range(NUM_CLASES):
    print(
        f"{CARACTERES[clase]}: "
        f"{class_weights[clase]:.4f}"
    )


# ============================================================
# 5. CONSTRUIR ARQUITECTURA CNN
# ============================================================

print("\n5. CONSTRUYENDO ARQUITECTURA CNN")

modelo = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(8, 8, 1)),

    # Primera convolucion
    tf.keras.layers.Conv2D(
        32,
        kernel_size=(3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    # Reduccion espacial
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

    # Segunda convolucion
    tf.keras.layers.Conv2D(
        64,
        kernel_size=(3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    # Aplanamiento
    tf.keras.layers.Flatten(),

    # Clasificador
    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.30),

    # Salida: 36 caracteres
    tf.keras.layers.Dense(
        NUM_CLASES,
        activation="softmax"
    )
])

modelo.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]
)

modelo.summary()


# ============================================================
# 6. CONFIGURAR CALLBACKS
# ============================================================

print("\n6. CONFIGURANDO ENTRENAMIENTO")

RUTA_MODELO = os.path.join(
    MODEL_DIR,
    "cnn_eprom.keras"
)

callbacks = [

    # Guardar la mejor version
    tf.keras.callbacks.ModelCheckpoint(
        filepath=RUTA_MODELO,
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    # Reducir aprendizaje si se estanca
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    ),

    # Detener si no mejora
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=7,
        restore_best_weights=True,
        verbose=1
    )
]


# ============================================================
# 7. ENTRENAMIENTO
# ============================================================

print("\n" + "=" * 65)
print("INICIANDO ENTRENAMIENTO")
print("=" * 65)

inicio = time.perf_counter()

historial = modelo.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    shuffle=True,

    verbose=1
)

tiempo_entrenamiento = time.perf_counter() - inicio

print("\nENTRENAMIENTO FINALIZADO")
print(f"Tiempo: {tiempo_entrenamiento:.2f} segundos")


# ============================================================
# 8. CARGAR MEJOR MODELO
# ============================================================

print("\n8. CARGANDO MEJOR MODELO")

modelo = tf.keras.models.load_model(RUTA_MODELO)

print("Mejor modelo cargado correctamente")


# ============================================================
# 9. EVALUACION FINAL CON DATOS DE PRUEBA
# ============================================================

print("\n" + "=" * 65)
print("EVALUACION FINAL")
print("=" * 65)

perdida, precision = modelo.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

probabilidades = modelo.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

predicciones = np.argmax(probabilidades, axis=1)

accuracy = accuracy_score(y_test, predicciones)

print("\nRESULTADOS")
print("-" * 50)

print(f"Precision de prueba: {accuracy * 100:.4f}%")
print(f"Perdida de prueba: {perdida:.6f}")

# Reporte por caracter
reporte = classification_report(
    y_test,
    predicciones,
    labels=np.arange(NUM_CLASES),
    target_names=CARACTERES,
    digits=4,
    zero_division=0
)

print("\nREPORTE POR CARACTER")
print(reporte)


# ============================================================
# 10. MATRIZ DE CONFUSION
# ============================================================

print("\n10. GENERANDO MATRIZ DE CONFUSION")

cm = confusion_matrix(
    y_test,
    predicciones,
    labels=np.arange(NUM_CLASES)
)

fig, ax = plt.subplots(figsize=(16, 14))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CARACTERES
)

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=False
)

ax.set_title("Matriz de confusion - CNN EPROM")
ax.set_xlabel("Caracter predicho")
ax.set_ylabel("Caracter real")

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "matriz_confusion.png"),
    dpi=200
)

plt.close()

print("Matriz guardada correctamente")


# ============================================================
# 11. GRAFICAS DE ENTRENAMIENTO
# ============================================================

print("\n11. GENERANDO GRAFICAS")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Precision
axes[0].plot(
    historial.history["accuracy"],
    label="Entrenamiento"
)

axes[0].plot(
    historial.history["val_accuracy"],
    label="Validacion"
)

axes[0].set_title("Precision durante el entrenamiento")
axes[0].set_xlabel("Epoca")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True)

# Perdida
axes[1].plot(
    historial.history["loss"],
    label="Entrenamiento"
)

axes[1].plot(
    historial.history["val_loss"],
    label="Validacion"
)

axes[1].set_title("Perdida durante el entrenamiento")
axes[1].set_xlabel("Epoca")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "curvas_entrenamiento.png"),
    dpi=200
)

plt.close()


# ============================================================
# 12. GUARDAR RESULTADOS
# ============================================================

resultados = {

    "modelo": "CNN EPROM",

    "muestras_entrenamiento": int(len(y_train)),

    "muestras_validacion": int(len(y_val)),

    "muestras_prueba": int(len(y_test)),

    "clases": CARACTERES,

    "arquitectura": modelo.to_json(),

    "epocas_realizadas": len(historial.history["loss"]),

    "tiempo_entrenamiento_segundos": float(
        tiempo_entrenamiento
    ),

    "accuracy_prueba": float(accuracy),

    "loss_prueba": float(perdida),

    "pesos_clases": class_weights,

    "reporte_clasificacion": reporte
}

with open(
    os.path.join(RESULT_DIR, "resultados_entrenamiento.json"),
    "w",
    encoding="utf-8"
) as archivo:

    json.dump(
        resultados,
        archivo,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 65)
print("ENTRENAMIENTO COMPLETADO")
print("=" * 65)

print("Modelo:", RUTA_MODELO)

print(
    "Resultados:",
    os.path.join(RESULT_DIR, "resultados_entrenamiento.json")
)

print(
    "Matriz de confusion:",
    os.path.join(RESULT_DIR, "matriz_confusion.png")
)

print(
    "Curvas:",
    os.path.join(RESULT_DIR, "curvas_entrenamiento.png")
)

print("\nTODOS LOS RESULTADOS FUERON GUARDADOS")
