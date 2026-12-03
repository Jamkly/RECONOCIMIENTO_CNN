
import numpy as np
import time
import json

from comparador import Comparador
from lector_memoria import RAIZ


# ==========================================
# CONFIGURACION
# ==========================================

CARPETA_SALIDA = RAIZ / "datos" / "simulados"

CARACTERES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

TAMANO_REGISTRO = 9

TAMANO_BLOQUE = 5000


# ==========================================
# SIMULADOR DEL HARDWARE
# ==========================================

class SimuladorHardware:

    def __init__(self, semilla=42):

        self.comparador = Comparador()

        self.patrones = (
            self.comparador.matrices
            .reshape(36, 64)
        )

        self.rng = np.random.default_rng(semilla)

    def generar_bloque(self, cantidad):

        # Generar matrices aleatorias de 64 bits
        matrices = self.rng.integers(
            0, 2,
            size=(cantidad, 64),
            dtype=np.uint8
        )

        # Comparar cada matriz con los 36 patrones
        diferencias = np.bitwise_xor(
            matrices[:, None, :],
            self.patrones[None, :, :]
        )

        # Calcular distancias de Hamming
        distancias = np.sum(
            diferencias,
            axis=2
        )

        # Seleccionar el patron mas parecido
        etiquetas = np.argmin(
            distancias,
            axis=1
        ).astype(np.uint8)

        # Distancia del patron ganador
        distancias_minimas = np.min(
            distancias,
            axis=1
        )

        # Detectar empates
        empates = np.sum(
            distancias == distancias_minimas[:, None],
            axis=1
        ) > 1

        # Convertir 64 bits en 8 bytes
        bytes_matrices = np.packbits(
            matrices,
            axis=1,
            bitorder="big"
        )

        # Construir registros de 9 bytes
        registros = np.empty(
            (cantidad, TAMANO_REGISTRO),
            dtype=np.uint8
        )

        registros[:, :8] = bytes_matrices
        registros[:, 8] = etiquetas

        return (
            registros,
            etiquetas,
            distancias_minimas,
            empates
        )

    def generar_muestra(self):

        registros, _, _, _ = self.generar_bloque(1)

        return registros[0].tobytes()


# ==========================================
# GENERACION DE ARCHIVOS BIN
# ==========================================

def generar_archivo(cantidad, semilla=42):

    simulador = SimuladorHardware(semilla)

    CARPETA_SALIDA.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta = (
        CARPETA_SALIDA
        / f"simulado_{cantidad}.bin"
    )

    conteo_clases = np.zeros(
        36,
        dtype=np.int64
    )

    total_empates = 0
    suma_distancias = 0
    generados = 0

    inicio = time.perf_counter()

    print("\n" + "=" * 60)
    print("GENERACION DE DATOS SIMULADOS")
    print("=" * 60)

    print("Muestras solicitadas:", cantidad)
    print("Semilla:", semilla)
    print("Archivo:", ruta.name)

    with open(ruta, "wb") as archivo:

        while generados < cantidad:

            bloque = min(
                TAMANO_BLOQUE,
                cantidad - generados
            )

            (
                registros,
                etiquetas,
                distancias,
                empates
            ) = simulador.generar_bloque(bloque)

            # Escribir directamente los bytes
            archivo.write(registros.tobytes())

            conteo_clases += np.bincount(
                etiquetas,
                minlength=36
            )

            total_empates += int(
                np.sum(empates)
            )

            suma_distancias += int(
                np.sum(distancias)
            )

            generados += bloque

            porcentaje = generados / cantidad * 100

            print(
                f"\rProgreso: {generados:,}/{cantidad:,}"
                f" | {porcentaje:6.2f}%",
                end="",
                flush=True
            )

    tiempo = time.perf_counter() - inicio

    tamano_real = ruta.stat().st_size

    tamano_esperado = cantidad * TAMANO_REGISTRO

    if tamano_real != tamano_esperado:

        raise RuntimeError(
            "El tamano del archivo es incorrecto"
        )

    similitud_media = (
        1 - suma_distancias / (cantidad * 64)
    ) * 100

    print("\n\nGENERACION COMPLETADA")

    print("Muestras:", generados)
    print("Tamano real:", tamano_real, "bytes")
    print("Tamano esperado:", tamano_esperado, "bytes")
    print(f"Tiempo: {tiempo:.3f} segundos")

    print(
        f"Velocidad: "
        f"{cantidad / tiempo:,.0f} muestras/s"
    )

    print(
        f"Similitud media: "
        f"{similitud_media:.2f}%"
    )

    print(
        f"Empates: {total_empates:,} "
        f"({total_empates / cantidad * 100:.2f}%)"
    )

    print("\nDISTRIBUCION DE CLASES")
    print("-" * 45)

    for i, caracter in enumerate(CARACTERES):

        n = int(conteo_clases[i])

        porcentaje = n / cantidad * 100

        print(
            f"{caracter} | "
            f"{n:8,d} muestras | "
            f"{porcentaje:6.2f}%"
        )

    # Guardar informacion del archivo generado
    estadisticas = {
        "archivo": ruta.name,
        "origen": "simulacion",
        "semilla": semilla,
        "muestras": cantidad,
        "bytes_por_muestra": TAMANO_REGISTRO,
        "tamano_bytes": tamano_real,
        "tiempo_segundos": tiempo,
        "similitud_media": similitud_media,
        "empates": total_empates,
        "criterio_desempate": "menor direccion",
        "probabilidad_bit_1": 0.5,
        "distribucion": {
            caracter: int(conteo_clases[i])
            for i, caracter in enumerate(CARACTERES)
        }
    }

    ruta_json = ruta.with_suffix(".json")

    with open(
        ruta_json,
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            estadisticas,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("\nArchivo BIN:", ruta)
    print("Estadisticas:", ruta_json)

    return ruta


# ==========================================
# VERIFICACION DEL SIMULADOR
# ==========================================

def verificar_simulador():

    simulador = SimuladorHardware(semilla=123)

    comparador = Comparador()

    registros, _, _, _ = (
        simulador.generar_bloque(100)
    )

    correctos = 0

    for registro in registros:

        matriz = np.unpackbits(
            registro[:8],
            bitorder="big"
        ).reshape(8, 8)

        etiqueta = int(registro[8])

        resultado = comparador.comparar(matriz)

        if etiqueta == resultado["etiqueta"]:

            correctos += 1

    print("=" * 60)
    print("VERIFICACION DEL SIMULADOR")
    print("=" * 60)

    print(f"Registros correctos: {correctos}/100")

    if correctos != 100:

        raise RuntimeError(
            "El simulador no coincide con el comparador"
        )

    print("SIMULADOR VERIFICADO CORRECTAMENTE")


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

if __name__ == "__main__":

    verificar_simulador()

    print("\nSELECCIONAR CANTIDAD DE MUESTRAS")

    print("1. 1.000 muestras")
    print("2. 10.000 muestras")
    print("3. 100.000 muestras")
    print("4. 1.000.000 muestras")
    print("5. Generar los cuatro archivos")
    print("6. Cantidad personalizada")

    opcion = input("\nSeleccion: ").strip()

    opciones = {
        "1": 1000,
        "2": 10000,
        "3": 100000,
        "4": 1000000
    }

    if opcion in opciones:

        cantidad = opciones[opcion]

        generar_archivo(
            cantidad,
            semilla=42 + cantidad
        )

    elif opcion == "5":

        for cantidad in opciones.values():

            generar_archivo(
                cantidad,
                semilla=42 + cantidad
            )

    elif opcion == "6":

        cantidad = int(
            input("Cantidad de muestras: ")
        )

        if cantidad <= 0:

            raise ValueError(
                "La cantidad debe ser positiva"
            )

        generar_archivo(
            cantidad,
            semilla=42 + cantidad
        )

    else:

        print("Opcion no valida")
