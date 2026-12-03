
import numpy as np
import matplotlib.pyplot as plt

from lector_memoria import leer_memoria, RAIZ


# ==========================================
# COMPARADOR MATEMATICO
# ==========================================

class Comparador:

    def __init__(self):

        self.patrones = leer_memoria()

        self.matrices = np.array(
            [p["matriz"] for p in self.patrones],
            dtype=np.uint8
        )

    def comparar(self, matriz):

        matriz = np.asarray(matriz)

        if matriz.shape != (8, 8):
            raise ValueError(
                "La matriz debe tener dimensiones 8x8"
            )

        if not np.all((matriz == 0) | (matriz == 1)):
            raise ValueError(
                "La matriz solo puede contener 0 y 1"
            )

        matriz = matriz.astype(np.uint8)

        # Comparacion XOR con los 36 patrones
        diferencias = np.bitwise_xor(
            self.matrices,
            matriz
        )

        # Distancia de Hamming de cada patron
        distancias = np.sum(
            diferencias,
            axis=(1, 2)
        )

        distancia_minima = int(np.min(distancias))

        # Detectar todos los posibles ganadores
        indices_ganadores = np.flatnonzero(
            distancias == distancia_minima
        )

        # Desempate provisional:
        # seleccionar la menor direccion
        indice_ganador = int(indices_ganadores[0])

        patron = self.patrones[indice_ganador]

        coincidencias = 64 - distancia_minima

        similitud = coincidencias / 64 * 100

        # Ordenar todos los patrones
        orden = np.argsort(
            distancias,
            kind="stable"
        )

        ranking = []

        for indice in orden:

            indice = int(indice)

            ranking.append({
                "caracter":
                    self.patrones[indice]["caracter"],

                "etiqueta":
                    self.patrones[indice]["etiqueta"],

                "distancia":
                    int(distancias[indice]),

                "coincidencias":
                    64 - int(distancias[indice]),

                "similitud":
                    (64 - int(distancias[indice]))
                    / 64 * 100
            })

        resultado = {
            "caracter": patron["caracter"],
            "etiqueta": patron["etiqueta"],

            "direccion_codificada":
                patron["direccion_codificada"],

            "direccion_real":
                patron["direccion_real"],

            "direccion_hex":
                patron["direccion_hex"],

            "distancia": distancia_minima,

            "coincidencias": coincidencias,

            "similitud": similitud,

            "matriz_ganadora":
                self.matrices[indice_ganador].copy(),

            "empate": len(indices_ganadores) > 1,

            "ganadores": [
                self.patrones[int(i)]["caracter"]
                for i in indices_ganadores
            ],

            "etiquetas_ganadoras": [
                int(i) for i in indices_ganadores
            ],

            "ranking": ranking
        }

        return resultado


# ==========================================
# MOSTRAR RESULTADOS
# ==========================================

def mostrar_resultado(matriz, resultado):

    print("\n" + "=" * 60)
    print("RESULTADO DEL COMPARADOR MATEMATICO")
    print("=" * 60)

    print("\nMatriz de entrada:\n")
    print(matriz)

    print("\nMatriz ganadora:\n")
    print(resultado["matriz_ganadora"])

    print("\nCaracter:", resultado["caracter"])
    print("Etiqueta:", resultado["etiqueta"])

    print(
        "Direccion codificada:",
        f"0x{resultado['direccion_codificada']:02X}"
    )

    print(
        "Direccion real:",
        resultado["direccion_hex"]
    )

    print("Bits diferentes:", resultado["distancia"])

    print(
        "Bits coincidentes:",
        resultado["coincidencias"],
        "/ 64"
    )

    print(
        "Similitud:",
        f"{resultado['similitud']:.2f}%"
    )

    print("Existe empate:", resultado["empate"])

    print(
        "Posibles ganadores:",
        resultado["ganadores"]
    )

    print("\nTOP 5 DE PATRONES MAS PARECIDOS")
    print("-" * 60)

    for i, p in enumerate(resultado["ranking"][:5]):

        print(
            f"{i + 1}. {p['caracter']} | "
            f"Diferencias: {p['distancia']:2d} | "
            f"Similitud: {p['similitud']:.2f}%"
        )


# ==========================================
# VISUALIZACION GRAFICA
# ==========================================

def visualizar_comparacion(matriz, resultado):

    ganadora = resultado["matriz_ganadora"]

    diferencias = np.bitwise_xor(
        matriz,
        ganadora
    )

    fig, ejes = plt.subplots(
        1, 3,
        figsize=(12, 4.5)
    )

    matrices = [
        matriz,
        ganadora,
        diferencias
    ]

    titulos = [
        "Matriz de entrada",
        f"Patron ganador: {resultado['caracter']}",
        "Bits diferentes (XOR)"
    ]

    mapas = [
        "binary",
        "binary",
        "Reds"
    ]

    for eje, datos, titulo, mapa in zip(
        ejes, matrices, titulos, mapas
    ):

        eje.imshow(
            datos,
            cmap=mapa,
            vmin=0,
            vmax=1,
            interpolation="nearest"
        )

        eje.set_title(titulo, fontweight="bold")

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
            linewidth=0.5
        )

        eje.tick_params(
            which="minor",
            bottom=False,
            left=False
        )

    fig.suptitle(
        f"COMPARADOR MATEMATICO | "
        f"Similitud: {resultado['similitud']:.2f}%",
        fontsize=14,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.90])

    ruta = RAIZ / "resultados" / "prueba_comparador.png"

    plt.savefig(
        ruta,
        dpi=200,
        bbox_inches="tight"
    )

    print("\nImagen guardada en:", ruta)

    plt.show()


# ==========================================
# PRUEBAS AUTOMATICAS
# ==========================================

def pruebas_automaticas(comparador):

    print("=" * 60)
    print("VERIFICACION DE LOS 36 PATRONES")
    print("=" * 60)

    correctos = 0

    for patron in comparador.patrones:

        matriz = np.array(
            patron["matriz"],
            dtype=np.uint8
        )

        resultado = comparador.comparar(matriz)

        correcto = (
            resultado["etiqueta"] == patron["etiqueta"]
            and resultado["distancia"] == 0
        )

        if correcto:
            correctos += 1

        estado = "CORRECTO" if correcto else "ERROR"

        print(
            f"Entrada: {patron['caracter']} | "
            f"Salida: {resultado['caracter']} | "
            f"Distancia: {resultado['distancia']} | "
            f"{estado}"
        )

    print("-" * 60)

    print(
        f"Patrones correctos: "
        f"{correctos}/{len(comparador.patrones)}"
    )

    if correctos != len(comparador.patrones):

        raise RuntimeError(
            "No se superaron las pruebas automaticas"
        )


# ==========================================
# PROGRAMA PRINCIPAL
# ==========================================

if __name__ == "__main__":

    comparador = Comparador()

    pruebas_automaticas(comparador)

    # Generador reproducible para las pruebas
    rng = np.random.default_rng(42)

    # Matriz completamente aleatoria
    matriz = rng.integers(
        0, 2,
        size=(8, 8),
        dtype=np.uint8
    )

    resultado = comparador.comparar(matriz)

    mostrar_resultado(matriz, resultado)

    visualizar_comparacion(matriz, resultado)
