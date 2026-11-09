from pathlib import Path
import csv
import json
import string
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATASET = BASE / 'dataset'
DATASET.mkdir(exist_ok=True)
CARACTERES = string.ascii_uppercase + string.ascii_lowercase + string.digits
EJEMPLOS_POR_CARACTER = 200
rng = np.random.default_rng(42)

# Fuente bitmap 5x7. Cada fila contiene cinco bits.
MAYUSCULAS = {
'A':['01110','10001','10001','11111','10001','10001','10001'],
'B':['11110','10001','10001','11110','10001','10001','11110'],
'C':['01111','10000','10000','10000','10000','10000','01111'],
'D':['11110','10001','10001','10001','10001','10001','11110'],
'E':['11111','10000','10000','11110','10000','10000','11111'],
'F':['11111','10000','10000','11110','10000','10000','10000'],
'G':['01111','10000','10000','10111','10001','10001','01111'],
'H':['10001','10001','10001','11111','10001','10001','10001'],
'I':['11111','00100','00100','00100','00100','00100','11111'],
'J':['00111','00010','00010','00010','10010','10010','01100'],
'K':['10001','10010','10100','11000','10100','10010','10001'],
'L':['10000','10000','10000','10000','10000','10000','11111'],
'M':['10001','11011','10101','10101','10001','10001','10001'],
'N':['10001','11001','10101','10011','10001','10001','10001'],
'O':['01110','10001','10001','10001','10001','10001','01110'],
'P':['11110','10001','10001','11110','10000','10000','10000'],
'Q':['01110','10001','10001','10001','10101','10010','01101'],
'R':['11110','10001','10001','11110','10100','10010','10001'],
'S':['01111','10000','10000','01110','00001','00001','11110'],
'T':['11111','00100','00100','00100','00100','00100','00100'],
'U':['10001','10001','10001','10001','10001','10001','01110'],
'V':['10001','10001','10001','10001','10001','01010','00100'],
'W':['10001','10001','10001','10101','10101','10101','01010'],
'X':['10001','10001','01010','00100','01010','10001','10001'],
'Y':['10001','10001','01010','00100','00100','00100','00100'],
'Z':['11111','00001','00010','00100','01000','10000','11111'],
}
MINUSCULAS = {
'a':['00000','00000','01110','00001','01111','10001','01111'],
'b':['10000','10000','10110','11001','10001','10001','11110'],
'c':['00000','00000','01111','10000','10000','10000','01111'],
'd':['00001','00001','01101','10011','10001','10001','01111'],
'e':['00000','00000','01110','10001','11111','10000','01111'],
'f':['00110','01001','01000','11100','01000','01000','01000'],
'g':['00000','01111','10001','10001','01111','00001','01110'],
'h':['10000','10000','10110','11001','10001','10001','10001'],
'i':['00100','00000','01100','00100','00100','00100','01110'],
'j':['00010','00000','00110','00010','00010','10010','01100'],
'k':['10000','10000','10010','10100','11000','10100','10010'],
'l':['01100','00100','00100','00100','00100','00100','01110'],
'm':['00000','00000','11010','10101','10101','10101','10101'],
'n':['00000','00000','10110','11001','10001','10001','10001'],
'o':['00000','00000','01110','10001','10001','10001','01110'],
'p':['00000','11110','10001','10001','11110','10000','10000'],
'q':['00000','01111','10001','10001','01111','00001','00001'],
'r':['00000','00000','10110','11001','10000','10000','10000'],
's':['00000','00000','01111','10000','01110','00001','11110'],
 't':['01000','01000','11110','01000','01000','01001','00110'],
'u':['00000','00000','10001','10001','10001','10011','01101'],
'v':['00000','00000','10001','10001','10001','01010','00100'],
'w':['00000','00000','10001','10001','10101','10101','01010'],
'x':['00000','00000','10001','01010','00100','01010','10001'],
'y':['00000','10001','10001','10001','01111','00001','01110'],
'z':['00000','00000','11111','00010','00100','01000','11111'],
}
NUMEROS = {
'0':['01110','10001','10011','10101','11001','10001','01110'],
'1':['00100','01100','00100','00100','00100','00100','01110'],
'2':['01110','10001','00001','00010','00100','01000','11111'],
'3':['11110','00001','00001','01110','00001','00001','11110'],
'4':['00010','00110','01010','10010','11111','00010','00010'],
'5':['11111','10000','10000','11110','00001','00001','11110'],
'6':['01111','10000','10000','11110','10001','10001','01110'],
'7':['11111','00001','00010','00100','01000','01000','01000'],
'8':['01110','10001','10001','01110','10001','10001','01110'],
'9':['01110','10001','10001','01111','00001','00001','11110'],
}
FUENTE = MAYUSCULAS | MINUSCULAS | NUMEROS
assert set(FUENTE) == set(CARACTERES)

def crear_patron(caracter):
    filas = FUENTE[caracter]
    if len(filas) != 7 or any(len(f) != 5 or set(f) - {'0','1'} for f in filas):
        raise ValueError(f'Patron invalido: {caracter}')
    matriz = np.zeros((8,8), dtype=np.uint8)
    matriz[:7,1:6] = np.array([[int(bit) for bit in fila] for fila in filas], dtype=np.uint8)
    return matriz

patrones = {c: crear_patron(c) for c in CARACTERES}

def distancia(a,b):
    return int(np.count_nonzero(a != b))

pares = sorted((distancia(patrones[a],patrones[b]),a,b)
               for i,a in enumerate(CARACTERES) for b in CARACTERES[i+1:])
print('Distancia minima entre patrones:', pares[0][0])
print('Pares mas cercanos:', pares[:12])
if pares[0][0] == 0:
    raise RuntimeError('Hay patrones base identicos. Corrige FUENTE antes de continuar.')

# Evitar muestras duplicadas y ambiguas: cada variacion debe estar
# estrictamente mas cerca de su propio patron que de cualquier otro.
registros = []
for etiqueta, caracter in enumerate(CARACTERES):
    base = patrones[caracter]
    vistos = set()
    intentos = 0
    while len(vistos) < EJEMPLOS_POR_CARACTER and intentos < 200000:
        intentos += 1
        matriz = base.copy()
        if vistos:
            cantidad = int(rng.integers(1, 4))
            indices = rng.choice(64, size=cantidad, replace=False)
            plano = matriz.reshape(-1)
            plano[indices] ^= 1
        clave = matriz.tobytes()
        if clave in vistos:
            continue
        d_propia = distancia(matriz, base)
        if any(distancia(matriz, otro) <= d_propia for c, otro in patrones.items() if c != caracter):
            continue
        vistos.add(clave)
        registros.append([*matriz.reshape(-1).tolist(), etiqueta])
    if len(vistos) < EJEMPLOS_POR_CARACTER:
        raise RuntimeError(f'Solo {len(vistos)} muestras validas para {caracter}.')

with open(DATASET/'patrones_base.json','w',encoding='utf-8') as f:
    json.dump({c:m.tolist() for c,m in patrones.items()},f,indent=2,ensure_ascii=False)
with open(DATASET/'etiquetas.json','w',encoding='utf-8') as f:
    json.dump({str(i):c for i,c in enumerate(CARACTERES)},f,indent=2,ensure_ascii=False)
with open(DATASET/'caracteres_8x8.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f)
    w.writerow([f'bit_{i}' for i in range(1,65)]+['etiqueta'])
    w.writerows(registros)
print(f'Dataset creado: {len(registros)} matrices, {len(CARACTERES)} clases.')
print('Carpeta:', DATASET)

fig, axs = plt.subplots(8,8,figsize=(12,12))
for ax,c in zip(axs.flat,CARACTERES):
    ax.imshow(patrones[c],cmap='gray_r',vmin=0,vmax=1,interpolation='nearest')
    ax.set_title(c)
    ax.set_xticks([]);ax.set_yticks([])
for ax in list(axs.flat)[len(CARACTERES):]:ax.axis('off')
fig.suptitle('62 patrones bitmap de 8x8')
fig.tight_layout(rect=[0,0,1,.97])
plt.show()
