
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import json

import numpy as np
import tensorflow as tf

# =====================================
# CONFIGURACION
# =====================================

BASE = Path(__file__).resolve().parent

MODELO = BASE / "modelos" / "cnn_caracteres.keras"
ETIQUETAS = BASE / "dataset" / "etiquetas.json"

modelo = tf.keras.models.load_model(MODELO)

with open(ETIQUETAS, encoding="utf-8") as f:
    etiquetas = json.load(f)

matriz = np.zeros((8, 8), dtype=np.float32)

TAM = 48
APAGADO = "#E5E7EB"
ENCENDIDO = "#1677D2"

# =====================================
# VENTANA PRINCIPAL
# =====================================

ventana = tk.Tk()
ventana.title("Reconocimiento de caracteres - CNN")
ventana.geometry("780x540")
ventana.resizable(False, False)

titulo = ttk.Label(
    ventana,
    text="RECONOCIMIENTO DE CARACTERES CON CNN",
    font=("Arial", 16, "bold")
)
titulo.pack(pady=18)

contenido = ttk.Frame(ventana)
contenido.pack(padx=20, pady=10)

# =====================================
# MATRIZ 8x8
# =====================================

panel_izquierdo = ttk.Frame(contenido)
panel_izquierdo.grid(row=0, column=0, padx=20)

ttk.Label(
    panel_izquierdo,
    text="Dibuja un carácter (8×8)",
    font=("Arial", 12)
).pack(pady=8)

canvas = tk.Canvas(
    panel_izquierdo,
    width=8*TAM,
    height=8*TAM,
    bg="white",
    highlightthickness=0
)
canvas.pack()

celdas = []

for fila in range(8):
    fila_celdas = []

    for columna in range(8):
        x1 = columna * TAM
        y1 = fila * TAM

        celda = canvas.create_rectangle(
            x1, y1,
            x1 + TAM, y1 + TAM,
            fill=APAGADO,
            outline="white",
            width=2
        )

        fila_celdas.append(celda)

    celdas.append(fila_celdas)

def actualizar_celda(fila, columna):
    color = ENCENDIDO if matriz[fila, columna] else APAGADO
    canvas.itemconfig(celdas[fila][columna], fill=color)

def pintar(evento):
    columna = evento.x // TAM
    fila = evento.y // TAM

    if 0 <= fila < 8 and 0 <= columna < 8:
        matriz[fila, columna] = 1
        actualizar_celda(fila, columna)

def borrar_pixel(evento):
    columna = evento.x // TAM
    fila = evento.y // TAM

    if 0 <= fila < 8 and 0 <= columna < 8:
        matriz[fila, columna] = 0
        actualizar_celda(fila, columna)

canvas.bind("<Button-1>", pintar)
canvas.bind("<B1-Motion>", pintar)

canvas.bind("<Button-3>", borrar_pixel)
canvas.bind("<B3-Motion>", borrar_pixel)

# =====================================
# RESULTADOS
# =====================================

panel_derecho = ttk.Frame(contenido)
panel_derecho.grid(row=0, column=1, padx=25, sticky="n")

ttk.Label(
    panel_derecho,
    text="Resultado de la CNN",
    font=("Arial", 13, "bold")
).pack(pady=10)

resultado = ttk.Label(
    panel_derecho,
    text="?",
    font=("Arial", 72, "bold")
)
resultado.pack(pady=8)

confianza = ttk.Label(
    panel_derecho,
    text="Confianza: --",
    font=("Arial", 13)
)
confianza.pack(pady=5)

ttk.Label(
    panel_derecho,
    text="Tres predicciones principales:",
    font=("Arial", 11)
).pack(pady=(25, 10))

predicciones = ttk.Label(
    panel_derecho,
    text="Sin predicciones",
    font=("Consolas", 12),
    justify="left"
)
predicciones.pack()

# =====================================
# FUNCIONES DE RECONOCIMIENTO
# =====================================

def reconocer():
    if not np.any(matriz):
        resultado.config(text="?")
        confianza.config(text="Matriz vacía")
        predicciones.config(text="Sin predicciones")
        return

    entrada = matriz.reshape(1, 8, 8, 1)

    probabilidades = modelo(
        entrada, training=False
    ).numpy()[0]

    mejores = np.argsort(probabilidades)[::-1][:3]

    indice = int(mejores[0])
    caracter = etiquetas[str(indice)]
    porcentaje = probabilidades[indice] * 100

    resultado.config(text=caracter)
    confianza.config(
        text=f"Confianza: {porcentaje:.2f}%"
    )

    texto = ""

    for posicion, i in enumerate(mejores, start=1):
        nombre = etiquetas[str(int(i))]
        probabilidad = probabilidades[i] * 100

        texto += (
            f"{posicion}. {nombre}  "
            f"{probabilidad:.2f}%\n"
        )

    predicciones.config(text=texto)

def limpiar():
    matriz.fill(0)

    for fila in range(8):
        for columna in range(8):
            actualizar_celda(fila, columna)

    resultado.config(text="?")
    confianza.config(text="Confianza: --")
    predicciones.config(text="Sin predicciones")

# =====================================
# BOTONES
# =====================================

botones = ttk.Frame(ventana)
botones.pack(pady=12)

ttk.Button(
    botones,
    text="RECONOCER",
    command=reconocer
).grid(row=0, column=0, padx=12)

ttk.Button(
    botones,
    text="LIMPIAR",
    command=limpiar
).grid(row=0, column=1, padx=12)

ttk.Label(
    ventana,
    text="Clic izquierdo: dibujar | Clic derecho: borrar",
    font=("Arial", 10)
).pack(pady=5)

ventana.mainloop()
