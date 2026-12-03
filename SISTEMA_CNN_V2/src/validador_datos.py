
from pathlib import Path
import json
import numpy as np

from comparador import Comparador
from lector_memoria import RAIZ


# ==========================================
# CONFIGURACION GENERAL
# ==========================================

TAMANO_REGISTRO = 9
NUM_CLASES = 36
TAMANO_BLOQUE = 5000

CARACTERES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

CARPETA_REALES = RAIZ / "datos" / "reales"
CARPETA_SIMULADOS = RAIZ / "datos" / "simulados"
CARPETA_RESULTADOS = RAIZ / "resultados"


# ==========================================
# VALIDADOR DE ARCHIVOS BIN
# ==========================================

class ValidadorDatos:

    def __init__(self):

        comparador = Comparador()

        self.patrones = comparador.matrices.reshape(
            NUM_CLASES, 64
        )

    def analizar(self, contenido, desplazamiento=0):

        disponibles = len(contenido) - desplazamiento

        cantidad = disponibles // TAMANO_REGISTRO

        sobrantes = disponibles % TAMANO_REGISTRO

        inicio = desplazamiento

        final = inicio + cantidad * TAMANO_REGISTRO

        registros = np.frombuffer(
            contenido[inicio:final],
            dtype=np.uint8
        ).reshape(-1, TAMANO_REGISTRO)

        etiquetas = registros[:, 8]

        validas = etiquetas < NUM_CLASES

        total_validas = int(np.sum(validas))

        total_invalidas = cantidad - total_validas

        correctos_estrictos = 0
        correctos_hamming = 0
        total_empates = 0

        suma_similitudes = 0.0

        conteo_clases = np.bincount(
            etiquetas[validas],
            minlength=NUM_CLASES
        )

        for inicio in range(
            0, cantidad, TAMANO_BLOQUE
        ):

            bloque = registros[
                inicio:inicio + TAMANO_BLOQUE
            ]

            matrices = np.unpackbits(
                bloque[:, :8],
                axis=1,
                bitorder="big"
            )

            y = bloque[:, 8]

            mascara = y < NUM_CLASES

            diferencias = np.bitwise_xor(
                matrices[:, None, :],
                self.patrones[None, :, :]
            )

            distancias = np.sum(
                diferencias,
                axis=2
            )

            minimas = np.min(
                distancias,
                axis=1
            )

            ganadores = np.argmin(
                distancias,
                axis=1
            )

            empates = np.sum(
                distancias == minimas[:, None],
                axis=1
            ) > 1

            total_empates += int(
                np.sum(empates)
            )

            correctos_estrictos += int(
                np.sum(ganadores == y)
            )

            filas = np.flatnonzero(mascara)

            # Distancia del caracter indicado
            # por el noveno byte
            distancias_etiquetas = distancias[
                filas,
                y[filas]
            ]

            # Aceptar cualquiera de los
            # caracteres ganadores empatados
            correctos_hamming += int(
                np.sum(
                    distancias_etiquetas
                    == minimas[filas]
                )
            )

            suma_similitudes += float(
                np.sum(
                    (64 - minimas) / 64 * 100
                )
            )

        def porcentaje(valor, total):

            if total == 0:
                return 0.0

            return valor / total * 100

        return {
            "desplazamiento": desplazamiento,

            "registros": cantidad,

            "bytes_sobrantes": sobrantes,

            "etiquetas_validas": total_validas,

            "etiquetas_invalidas": total_invalidas,

            "porcentaje_etiquetas_validas":
                porcentaje(total_validas, cantidad),

            "correctos_estrictos":
                correctos_estrictos,

            "correctos_hamming":
                correctos_hamming,


            "precision_estricta": porcentaje(correctos_estrictos, total_validas),
            "precision_hamming": porcentaje(correctos_hamming, total_validas),
    


            "precision_entre_etiquetas_validas":
                porcentaje(
                    correctos_hamming,
                    total_validas
                ),

            "empates": total_empates,

            "porcentaje_empates":
                porcentaje(total_empates, cantidad),

            "similitud_media":
                suma_similitudes / cantidad
                if cantidad else 0.0,

            "distribucion": {
                c: int(conteo_clases[i])
                for i, c in enumerate(CARACTERES)
            }
        }


# ==========================================
# MOSTRAR INFORMACION
# ==========================================

def mostrar_resultado(resultado):

    print(
        "Desplazamiento:",
        resultado["desplazamiento"]
    )

    print(
        "Registros completos:",
        resultado["registros"]
    )

    print(
        "Bytes sobrantes:",
        resultado["bytes_sobrantes"]
    )

    print(
        "Etiquetas validas:",
        resultado["etiquetas_validas"]
    )

    print(
        "Etiquetas invalidas:",
        resultado["etiquetas_invalidas"]
    )

    print(
        "Porcentaje de etiquetas validas:",
        f"{resultado['porcentaje_etiquetas_validas']:.2f}%"
    )

    print(
        "Ganadores estrictamente correctos:",
        resultado["correctos_estrictos"]
    )

    print(
        "Ganadores compatibles con Hamming:",
        resultado["correctos_hamming"]
    )

    print(
        "Precision estricta:",
        f"{resultado['precision_estricta']:.2f}%"
    )

    print(
        "Precision Hamming:",
        f"{resultado['precision_hamming']:.2f}%"
    )

    print(
        "Precision entre etiquetas validas:",
        f"{resultado['precision_entre_etiquetas_validas']:.2f}%"
    )

    print(
        "Empates:",
        resultado["empates"]
    )

    print(
        "Porcentaje de empates:",
        f"{resultado['porcentaje_empates']:.2f}%"
    )

    print(
        "Similitud media:",
        f"{resultado['similitud_media']:.2f}%"
    )


# ==========================================
# VALIDAR ARCHIVO
# ==========================================

def validar_archivo(ruta, origen):

    ruta = Path(ruta)

    contenido = ruta.read_bytes()

    validador = ValidadorDatos()

    print("\n" + "=" * 65)
    print("VALIDACION DE ARCHIVO BIN")
    print("=" * 65)

    print("Archivo:", ruta.name)
    print("Origen:", origen)
    print("Tamano:", len(contenido), "bytes")
    print("-" * 65)

    resultado = validador.analizar(
        contenido,
        desplazamiento=0
    )

    mostrar_resultado(resultado)

    # Evaluar compatibilidad con el protocolo
    compatible = (
        resultado["registros"] > 0
        and resultado["bytes_sobrantes"] == 0
        and resultado["etiquetas_invalidas"] == 0
        and resultado["correctos_hamming"]
        == resultado["registros"]
    )

    estricto = (
        compatible
        and resultado["correctos_estrictos"]
        == resultado["registros"]
    )

    if estricto:

        estado = "VALIDADO ESTRICTAMENTE"

    elif compatible:

        estado = "COMPATIBLE CON HAMMING"

    else:

        estado = "REQUIERE REVISION"

    print("\nESTADO:", estado)

    informe = {
        "archivo": ruta.name,
        "origen": origen,
        "tamano_bytes": len(contenido),
        "estado": estado,
        "resultado": resultado
    }

    # Buscar problemas de sincronizacion
    # solamente en archivos que requieren revision
    if not compatible:

        print("\nANALISIS DE SINCRONIZACION")
        print("-" * 65)

        print(
            f"{'OFFSET':<10}"
            f"{'REGISTROS':<12}"
            f"{'VALIDAS':<12}"
            f"{'HAMMING':<12}"
            f"PRECISION"
        )

        desplazamientos = []

        for offset in range(
            min(9, len(contenido))
        ):

            r = validador.analizar(
                contenido,
                desplazamiento=offset
            )

            desplazamientos.append(r)

            print(
                f"{offset:<10}"
                f"{r['registros']:<12}"
                f"{r['etiquetas_validas']:<12}"
                f"{r['correctos_hamming']:<12}"
                f"{r['precision_hamming']:.2f}%"
            )

        informe["sincronizacion"] = desplazamientos

    CARPETA_RESULTADOS.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_informe = (
        CARPETA_RESULTADOS
        / f"validacion_{origen}_{ruta.stem}.json"
    )

    with open(
        ruta_informe,
        "w",
        encoding="utf-8"
    ) as archivo:

        json.dump(
            informe,
            archivo,
            indent=4,
            ensure_ascii=False
        )

    print("\nInforme guardado en:")
    print(ruta_informe)

    return informe


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

if __name__ == "__main__":

    print("=" * 65)
    print("VALIDADOR DE DATOS DEL SISTEMA CNN")
    print("=" * 65)

    print("1. Validar archivos simulados")
    print("2. Validar archivos reales")
    print("3. Validar todos los archivos")
    print("4. Seleccionar archivo manualmente")

    opcion = input("\nSeleccion: ").strip()

    archivos = []

    if opcion in ("1", "3"):

        archivos.extend(
            (ruta, "simulado")
            for ruta in sorted(
                CARPETA_SIMULADOS.glob("*.bin")
            )
        )

    if opcion in ("2", "3"):

        archivos.extend(
            (ruta, "real")
            for ruta in sorted(
                CARPETA_REALES.glob("*.bin")
            )
        )

    if opcion == "4":

        ruta = Path(
            input("Ruta del archivo BIN: ")
            .strip()
            .strip('"')
        )

        if not ruta.is_file():

            raise FileNotFoundError(ruta)

        archivos.append(
            (ruta, "manual")
        )

    if not archivos:

        print("No se encontraron archivos")

    else:

        informes = []

        for ruta, origen in archivos:

            informe = validar_archivo(
                ruta,
                origen
            )

            informes.append(informe)

        print("\n" + "=" * 65)
        print("RESUMEN FINAL")
        print("=" * 65)

        for informe in informes:

            print(
                f"{informe['archivo']}: "
                f"{informe['estado']}"
            )
