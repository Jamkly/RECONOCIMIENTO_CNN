
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox, Slider

BASE = Path(__file__).resolve().parent
DATASET = BASE / "dataset"

# Cargar correspondencia entre etiquetas y caracteres
with open(DATASET / "etiquetas.json", encoding="utf-8") as f:
    etiquetas = json.load(f)

# Cargar patrones originales
with open(DATASET / "patrones_base.json", encoding="utf-8") as f:
    patrones = json.load(f)

# Cargar todas las matrices
muestras = {}

with open(DATASET / "caracteres_8x8.csv", newline="", encoding="utf-8") as f:
    lector = csv.DictReader(f)

    for fila in lector:
        etiqueta = int(fila["etiqueta"])
        caracter = etiquetas[str(etiqueta)]

        matriz = np.array(
            [int(fila[f"bit_{i}"]) for i in range(1, 65)],
            dtype=np.uint8
        ).reshape(8, 8)

        muestras.setdefault(caracter, []).append(matriz)

caracteres = list(patrones.keys())
actual = [0]
pagina = [0]

fig, ejes = plt.subplots(3, 5, figsize=(13, 9))
plt.subplots_adjust(bottom=0.19, top=0.88, hspace=0.45)

titulo = fig.suptitle("", fontsize=15, fontweight="bold")

def dibujar():
    caracter = caracteres[actual[0]]
    original = np.array(patrones[caracter], dtype=np.uint8)
    lista = muestras[caracter]

    titulo.set_text(
        f"Caracter: {caracter} | "
        f"{len(lista)} muestras | Pagina {pagina[0] + 1}"
    )

    for i, ax in enumerate(ejes.flat):
        ax.clear()
        indice = pagina[0] * 14 + i - 1

        if i == 0:
            matriz = original
            nombre = "PATRON BASE"
            diferencia = 0
        elif 0 <= indice < len(lista):
            matriz = lista[indice]
            nombre = f"Muestra {indice + 1}"
            diferencia = np.count_nonzero(matriz != original)
        else:
            ax.axis("off")
            continue

        ax.imshow(
            matriz,
            cmap="gray_r",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )
        ax.set_title(f"{nombre}\n{diferencia} bits diferentes", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.canvas.draw_idle()

def siguiente(event):
    cantidad = len(muestras[caracteres[actual[0]]])
    max_pagina = (cantidad - 1) // 14

    if pagina[0] < max_pagina:
        pagina[0] += 1
        dibujar()

def anterior(event):
    if pagina[0] > 0:
        pagina[0] -= 1
        dibujar()

def cambiar_caracter(texto):
    if texto in caracteres:
        actual[0] = caracteres.index(texto)
        pagina[0] = 0
        dibujar()
    else:
        print("Caracter no valido:", repr(texto))

def aleatorio(event):
    actual[0] = np.random.randint(len(caracteres))
    cantidad = len(muestras[caracteres[actual[0]]])
    pagina[0] = np.random.randint((cantidad - 1) // 14 + 1)
    dibujar()

# Botones
ax_anterior = plt.axes((0.12, 0.06, 0.16, 0.055))
ax_siguiente = plt.axes((0.31, 0.06, 0.16, 0.055))
ax_aleatorio = plt.axes((0.50, 0.06, 0.16, 0.055))
ax_texto = plt.axes((0.76, 0.06, 0.13, 0.055))

btn_anterior = Button(ax_anterior, "Anterior")
btn_siguiente = Button(ax_siguiente, "Siguiente")
btn_aleatorio = Button(ax_aleatorio, "Aleatorio")
entrada = TextBox(ax_texto, "Caracter: ", initial="A")

btn_anterior.on_clicked(anterior)
btn_siguiente.on_clicked(siguiente)
btn_aleatorio.on_clicked(aleatorio)
entrada.on_submit(cambiar_caracter)

dibujar()
plt.show()
