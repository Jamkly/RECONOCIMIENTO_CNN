
import serial
import numpy as np
import tensorflow as tf
import json

from pathlib import Path

# ==========================================
# CONFIGURACION
# ==========================================

BASE = Path(__file__).resolve().parent

PUERTO = 'COM5'
BAUDIOS = 9600

RUTA_MODELO = BASE / "modelos" / "cnn_caracteres.keras"
RUTA_ETIQUETAS = BASE / "dataset" / "etiquetas.json"

# ==========================================
# CARGAR INTELIGENCIA ARTIFICIAL
# ==========================================

print("Cargando modelo CNN...")

modelo = tf.keras.models.load_model(RUTA_MODELO)

with open(RUTA_ETIQUETAS, encoding="utf-8") as archivo:
    etiquetas = json.load(archivo)

print("Modelo cargado correctamente.")
print("Clases disponibles:", len(etiquetas))

# ==========================================
# ALMACENAMIENTO
# ==========================================

datos = []

# ==========================================
# RECONOCIMIENTO DE MATRIZ
# ==========================================

def reconocer_matriz(datos):

    # Convertir las 8 filas en matriz 8x8
    matriz = np.array(datos, dtype=np.float32)

    print("\n================================")
    print("          MATRIZ 8 x 8")
    print("================================")

    for fila in matriz:
        print(" ".join(map(str, fila.astype(int))))

    # Preparar entrada para la CNN
    entrada = matriz.reshape(1, 8, 8, 1)

    # Realizar prediccion
    probabilidades = modelo(
        entrada,
        training=False
    ).numpy()[0]

    # Obtener las 3 clases mas probables
    mejores = np.argsort(probabilidades)[::-1][:3]

    indice = int(mejores[0])

    caracter = etiquetas[str(indice)]

    confianza = probabilidades[indice] * 100

    # Mostrar resultado
    print("\n================================")
    print("       RESULTADO DE LA CNN")
    print("================================")

    print("Caracter reconocido:", caracter)
    print(f"Confianza: {confianza:.2f}%")

    print("\nTres predicciones principales:")

    for posicion, i in enumerate(mejores, start=1):

        nombre = etiquetas[str(int(i))]
        porcentaje = probabilidades[i] * 100

        print(
            f"{posicion}. {nombre} - "
            f"{porcentaje:.2f}%"
        )

    print("================================\n")


# ==========================================
# RECEPCION SERIAL
# ==========================================

conexion = None

try:

    conexion = serial.Serial(
        PUERTO,
        BAUDIOS,
        timeout=2
    )

    print("\n================================")
    print("       RECEPTOR SERIAL + CNN")
    print("================================")

    print("Puerto:", PUERTO)
    print("Baudios:", BAUDIOS)
    print("Esperando datos...\n")

    while True:

        trama = conexion.readline()

        if trama:

            recibido = trama.decode(
                'ascii',
                errors='replace'
            ).strip()

            # Verificar estructura de trama
            if len(recibido) == 10:

                if recibido[0] == '0' and recibido[9] == '1':

                    bits = recibido[1:9]

                    if all(b in '01' for b in bits):

                        # Convertir bits a valores enteros
                        fila = [int(b) for b in bits]

                        datos.append(fila)

                        decimal = int(bits, 2)

                        print("Dato recibido:", bits)
                        print("Decimal:", decimal)

                        print(
                            "Filas almacenadas:",
                            len(datos)
                        )

                        print("--------------------------")

                        # Al completar 8 filas
                        if len(datos) == 8:

                            matriz = datos.copy()

                            # Procesar matriz con la CNN
                            reconocer_matriz(matriz)

                            # Preparar siguiente matriz
                            datos.clear()

                            print(
                                "Matriz procesada."
                            )

                            print(
                                "Esperando siguientes datos...\n"
                            )

except serial.SerialException as e:

    print("Error de conexion:", e)

except KeyboardInterrupt:

    print("\nPrograma detenido.")

finally:

    if conexion is not None and conexion.is_open:
        conexion.close()

    print("Conexion serial cerrada.")
