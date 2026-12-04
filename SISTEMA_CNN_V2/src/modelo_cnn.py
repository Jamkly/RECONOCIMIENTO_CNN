"""Arquitecturas CNN candidatas para reconocimiento de caracteres 8x8.

No realiza entrenamiento. Define dos modelos para comparar en la etapa 7.
"""

from tensorflow import keras
from tensorflow.keras import layers, regularizers

IMG_SHAPE = (8, 8, 1)
NUM_CLASSES = 36
LEARNING_RATE = 1e-3
L2_FACTOR = 1e-4

CLASS_NAMES = [str(i) for i in range(10)] + [chr(c) for c in range(ord("A"), ord("Z") + 1)]


def _conv(x, filters: int, name: str):
    """Capa convolucional 3x3 con padding para conservar dimensiones."""
    return layers.Conv2D(
        filters=filters,
        kernel_size=(3, 3),
        padding="same",
        activation="relu",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(L2_FACTOR),
        name=name,
    )(x)


def crear_cnn_compacta(learning_rate: float = LEARNING_RATE):
    """CNN compacta: menor cantidad de parámetros; candidata base."""
    entradas = keras.Input(shape=IMG_SHAPE, name="matriz_8x8")

    x = _conv(entradas, 16, "conv1_16")
    x = _conv(x, 16, "conv2_16")
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool_2x2")(x)
    x = layers.Dropout(0.10, name="dropout_conv1")(x)

    x = _conv(x, 32, "conv3_32")
    x = _conv(x, 32, "conv4_32")
    x = layers.Flatten(name="aplanamiento")(x)
    x = layers.Dense(
        64,
        activation="relu",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(L2_FACTOR),
        name="densa_64",
    )(x)
    x = layers.Dropout(0.25, name="dropout_denso")(x)
    salidas = layers.Dense(NUM_CLASSES, activation="softmax", name="clasificacion_36")(x)

    modelo = keras.Model(entradas, salidas, name="CNN_compacta_8x8")
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def crear_cnn_profunda(learning_rate: float = LEARNING_RATE):
    """CNN de mayor capacidad: candidata para comparar con la compacta."""
    entradas = keras.Input(shape=IMG_SHAPE, name="matriz_8x8")

    x = _conv(entradas, 24, "conv1_24")
    x = _conv(x, 24, "conv2_24")
    x = layers.MaxPooling2D(pool_size=(2, 2), name="pool_2x2")(x)
    x = layers.Dropout(0.15, name="dropout_conv1")(x)

    x = _conv(x, 48, "conv3_48")
    x = _conv(x, 48, "conv4_48")
    x = layers.Flatten(name="aplanamiento")(x)
    x = layers.Dense(
        64,
        activation="relu",
        kernel_initializer="he_normal",
        kernel_regularizer=regularizers.l2(L2_FACTOR),
        name="densa_64",
    )(x)
    x = layers.Dropout(0.30, name="dropout_denso")(x)
    salidas = layers.Dense(NUM_CLASSES, activation="softmax", name="clasificacion_36")(x)

    modelo = keras.Model(entradas, salidas, name="CNN_profunda_8x8")
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def crear_modelo(nombre: str = "compacta", learning_rate: float = LEARNING_RATE):
    """Crea una arquitectura por nombre: 'compacta' o 'profunda'."""
    nombre = nombre.strip().lower()
    if nombre == "compacta":
        return crear_cnn_compacta(learning_rate)
    if nombre == "profunda":
        return crear_cnn_profunda(learning_rate)
    raise ValueError("Arquitectura desconocida. Usa 'compacta' o 'profunda'.")
