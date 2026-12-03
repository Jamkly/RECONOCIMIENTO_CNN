
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# CONFIGURACION GENERAL
# ==========================================

RAIZ = Path(__file__).resolve().parent.parent

ARCHIVO_MEMORIA = RAIZ / "memoria" / "num_mayus.bin"
ARCHIVO_JSON = RAIZ / "memoria" / "patrones.json"
ARCHIVO_IMAGEN = RAIZ / "resultados" / "patrones_eprom.png"

CARACTERES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

NUM_PATRONES = len(CARACTERES)
BYTES_POR_PATRON = 8
BYTES_UTILIZADOS = NUM_PATRONES * BYTES_POR_PATRON


# ==========================================
# LECTURA DE LA MEMORIA EPROM
# ==========================================

def leer_memoria():

    contenido = ARCHIVO_MEMORIA.read_bytes()

    if len(contenido) < BYTES_UTILIZADOS:
        raise ValueError("Archivo de memoria incompleto")

    patrones = []

    for etiqueta, caracter in enumerate(CARACTERES):

        direccion = etiqueta * BYTES_POR_PATRON

        datos = contenido[
            direccion:direccion + BYTES_POR_PATRON
        ]

        # Convertir los 8 bytes en 64 bits
        matriz = np.unpackbits(
            np.frombuffer(datos, dtype=np.uint8),
            bitorder="big"
        ).reshape(8, 8)

        patron = {
            "etiqueta": etiqueta,
            "caracter": caracter,
            "direccion_codificada": etiqueta,
            "direccion_real": direccion,
            "direccion_hex": f"0x{direccion:03X}",
            "bytes": list(datos),
            "bytes_hex": [f"{b:02X}" for b in datos],
            "matriz": matriz.tolist()
        }

        patrones.append(patron)

    return patrones


# ==========================================
# INFORMACION DE LA MEMORIA
# ==========================================

def mostrar_informacion(patrones):

    contenido = ARCHIVO_MEMORIA.read_bytes()
    resto = contenido[BYTES_UTILIZADOS:]

    print("=" * 65)
    print("LECTURA DE MEMORIA EPROM")
    print("=" * 65)

    print(f"Archivo: {ARCHIVO_MEMORIA.name}")
    print(f"Tamano total: {len(contenido)} bytes")
    print(f"Patrones encontrados: {len(patrones)}")
    print(f"Bytes utilizados: {BYTES_UTILIZADOS}")
    print(f"Bytes restantes: {len(resto)}")
    print(f"Relleno FF: {all(b == 255 for b in resto)}")

    print("-" * 65)

    print(
        f"{'CLASE':<8}"
        f"{'CARACTER':<12}"
        f"{'DIR. COD.':<12}"
        f"{'DIR. REAL':<12}"
        f"CONTENIDO HEX"
    )

    print("-" * 65)

    for p in patrones:

        datos_hex = " ".join(p["bytes_hex"])

        print(
            f"{p['etiqueta']:<8}"
            f"{p['caracter']:<12}"
            f"0x{p['direccion_codificada']:02X}        "
            f"{p['direccion_hex']:<12}"
            f"{datos_hex}"
        )


# ==========================================
# GUARDAR PATRONES EN JSON
# ==========================================

def guardar_patrones(patrones):

    informacion = {
        "archivo_origen": ARCHIVO_MEMORIA.name,
        "numero_clases": NUM_PATRONES,
        "dimension_matriz": [8, 8],
        "bytes_por_patron": BYTES_POR_PATRON,
        "orden_bits": "MSB primero",
        "patrones": patrones
    }

    with open(ARCHIVO_JSON, "w", encoding="utf-8") as archivo:

        json.dump(
            informacion,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("\nPatrones guardados en:")
    print(ARCHIVO_JSON)


# ==========================================
# VISUALIZACION DE LOS 36 PATRONES
# ==========================================

def visualizar_patrones(patrones):

    fig, ejes = plt.subplots(
        6, 6,
        figsize=(11, 12)
    )

    fig.suptitle(
        "PATRONES ORIGINALES DE LA MEMORIA EPROM",
        fontsize=16,
        fontweight="bold"
    )

    for eje, patron in zip(ejes.flat, patrones):

        matriz = np.array(patron["matriz"])

        eje.imshow(
            matriz,
            cmap="binary",
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        eje.set_title(
            f"{patron['caracter']} | "
            f"{patron['direccion_hex']}",
            fontsize=11,
            fontweight="bold"
        )

        eje.set_xticks([])
        eje.set_yticks([])

        eje.set_xticks(
            np.arange(-0.5, 8, 1),
            minor=True
        )

        eje.set_yticks(
            np.arange(-0.5, 8, 1),
            minor=True
        )

        eje.grid(
            which="minor",
            color="gray",
            linewidth=0.4
        )

        eje.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plt.savefig(
        ARCHIVO_IMAGEN,
        dpi=200,
        bbox_inches="tight"
    )

    print("\nImagen guardada en:")
    print(ARCHIVO_IMAGEN)

    plt.show()


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

if __name__ == "__main__":

    patrones = leer_memoria()

    mostrar_informacion(patrones)

    guardar_patrones(patrones)

    visualizar_patrones(patrones)
