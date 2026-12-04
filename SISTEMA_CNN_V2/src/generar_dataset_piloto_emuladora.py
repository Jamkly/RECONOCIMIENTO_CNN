#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
FASE B2 - Generador del dataset piloto para la CNN emuladora.

Genera matrices aleatorias 8x8 y etiqueta cada una mediante el comparador
de distancia de Hamming. En caso de empate, selecciona la menor direccion
real de EPROM.

IMPORTANTE:
- Los datos son SINTETICOS, generados por software.
- No son capturas ni mediciones obtenidas del hardware fisico.
- No modifica los modelos CNN V3 ni el dataset de reconocimiento V3.
- El archivo BIN de 9 bytes almacena 8 bytes de matriz + 1 byte de etiqueta
  (0..35), NO la direccion fisica absoluta de EPROM.
- La direccion fisica se conserva por separado como uint16 en el NPZ y CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------
# RUTAS E IMPORTACIONES DEL PROYECTO
# ---------------------------------------------------------------------

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from lector_memoria import leer_memoria, ARCHIVO_MEMORIA
    from comparador import Comparador
except Exception as exc:
    raise SystemExit(
        "No se pudieron importar lector_memoria.py y comparador.py. "
        "Coloca este script dentro de la carpeta src del proyecto.\n"
        f"Detalle: {exc}"
    )


# ---------------------------------------------------------------------
# CONFIGURACION
# ---------------------------------------------------------------------

CANTIDAD_PREDETERMINADA = 100_000
SEMILLA_PREDETERMINADA = 20261204
TAMANO_BLOQUE = 5_000
NUM_BITS = 64
NUM_CLASES_ESPERADAS = 36

CARPETA_SALIDA = (
    PROJECT_ROOT
    / "datos"
    / "emuladora"
    / "piloto_100k_v1"
)

NOMBRE_NPZ = "dataset_piloto_emuladora_v1.npz"
NOMBRE_BIN = "registros_piloto_9bytes_v1.bin"
NOMBRE_CSV = "muestras_piloto_emuladora_v1.csv"
NOMBRE_DISTRIBUCION = "distribucion_clases_piloto_v1.csv"
NOMBRE_JSON = "resumen_piloto_emuladora_v1.json"


# ---------------------------------------------------------------------
# UTILIDADES
# ---------------------------------------------------------------------

def sha256_archivo(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


def guardar_json(ruta: Path, contenido: dict) -> None:
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(
            contenido,
            f,
            indent=4,
            ensure_ascii=False
        )


def validar_patrones(patrones: list[dict]) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    if len(patrones) != NUM_CLASES_ESPERADAS:
        raise ValueError(
            f"Se esperaban {NUM_CLASES_ESPERADAS} patrones y se encontraron "
            f"{len(patrones)}."
        )

    # Orden explicito por direccion fisica ascendente.
    patrones_ordenados = sorted(
        patrones,
        key=lambda p: int(p["direccion_real"])
    )

    direcciones = np.array(
        [int(p["direccion_real"]) for p in patrones_ordenados],
        dtype=np.uint16
    )
    etiquetas = np.array(
        [int(p["etiqueta"]) for p in patrones_ordenados],
        dtype=np.uint8
    )
    matrices = np.array(
        [p["matriz"] for p in patrones_ordenados],
        dtype=np.uint8
    )

    if matrices.shape != (36, 8, 8):
        raise ValueError(
            f"Dimensiones de patrones incorrectas: {matrices.shape}"
        )

    if not np.all((matrices == 0) | (matrices == 1)):
        raise ValueError("Los patrones EPROM contienen valores distintos de 0 y 1.")

    if len(np.unique(direcciones)) != 36:
        raise ValueError("Hay direcciones EPROM repetidas.")

    if len(np.unique(etiquetas)) != 36:
        raise ValueError("Hay etiquetas repetidas.")

    if not np.all(np.diff(direcciones.astype(np.int32)) > 0):
        raise ValueError("No se pudo establecer el orden ascendente de direcciones.")

    return matrices.reshape(36, 64), etiquetas, patrones_ordenados


def calcular_etiquetas(
    matrices: np.ndarray,
    patrones_planos: np.ndarray,
    etiquetas_patrones: np.ndarray,
    direcciones_patrones: np.ndarray
):
    """
    matrices: (n, 64), valores binarios.
    Los patrones se reciben ordenados por direccion EPROM ascendente.
    np.argmax sobre la mascara de ganadores selecciona el primer ganador,
    es decir, la menor direccion fisica.
    """
    diferencias = np.bitwise_xor(
        matrices[:, None, :],
        patrones_planos[None, :, :]
    )

    distancias = np.sum(
        diferencias,
        axis=2,
        dtype=np.uint8
    )

    distancias_minimas = np.min(distancias, axis=1)
    mascara_ganadores = distancias == distancias_minimas[:, None]
    cantidad_ganadores = np.sum(
        mascara_ganadores,
        axis=1
    ).astype(np.uint8)

    # Como los patrones estan ordenados por direccion ascendente,
    # el primer ganador es siempre la menor direccion EPROM.
    posicion_ganadora = np.argmax(
        mascara_ganadores,
        axis=1
    )

    etiquetas = etiquetas_patrones[posicion_ganadora]
    direcciones = direcciones_patrones[posicion_ganadora]
    empates = cantidad_ganadores > 1

    return (
        etiquetas.astype(np.uint8),
        direcciones.astype(np.uint16),
        distancias_minimas.astype(np.uint8),
        empates,
        cantidad_ganadores
    )


def verificar_con_comparador(
    comparador: Comparador,
    X: np.ndarray,
    y: np.ndarray,
    direcciones: np.ndarray,
    cantidad: int = 256
) -> dict:
    """
    Contrasta una muestra del generador vectorizado contra Comparador.comparar.
    """
    rng = np.random.default_rng(SEMILLA_PREDETERMINADA + 1)
    n = min(cantidad, len(X))
    indices = rng.choice(len(X), size=n, replace=False)

    correctas_etiqueta = 0
    correctas_direccion = 0

    for idx in indices:
        matriz = X[idx].reshape(8, 8)
        resultado = comparador.comparar(matriz)

        if int(resultado["etiqueta"]) == int(y[idx]):
            correctas_etiqueta += 1

        if int(resultado["direccion_real"]) == int(direcciones[idx]):
            correctas_direccion += 1

    if correctas_etiqueta != n or correctas_direccion != n:
        raise RuntimeError(
            "El generador piloto no coincide con Comparador.comparar: "
            f"etiquetas {correctas_etiqueta}/{n}, "
            f"direcciones {correctas_direccion}/{n}."
        )

    return {
        "muestras_contrastadas": int(n),
        "etiquetas_coincidentes": int(correctas_etiqueta),
        "direcciones_coincidentes": int(correctas_direccion),
        "coincidencia": 1.0
    }


# ---------------------------------------------------------------------
# VISUALIZACIONES
# ---------------------------------------------------------------------

def guardar_graficos(
    carpeta: Path,
    caracteres: list[str],
    conteo_clases: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    distancias: np.ndarray,
    empates: np.ndarray
) -> None:
    # Distribucion natural de las 36 clases.
    fig, ax = plt.subplots(figsize=(14, 6))
    posiciones = np.arange(len(caracteres))
    barras = ax.bar(posiciones, conteo_clases)

    ax.set_title(
        "Dataset piloto: distribución natural de las clases",
        fontsize=15,
        fontweight="bold"
    )
    ax.set_xlabel("Clase / carácter")
    ax.set_ylabel("Cantidad de matrices")
    ax.set_xticks(posiciones)
    ax.set_xticklabels(caracteres)
    ax.grid(axis="y", alpha=0.25)

    for barra, valor in zip(barras, conteo_clases):
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            barra.get_height(),
            f"{int(valor):,}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90
        )

    fig.tight_layout()
    fig.savefig(
        carpeta / "distribucion_clases_piloto_v1.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close(fig)

    # Una matriz de ejemplo por clase.
    fig, axes = plt.subplots(6, 6, figsize=(12, 13))
    fig.suptitle(
        "Ejemplos de matrices aleatorias etiquetadas por el comparador",
        fontsize=14,
        fontweight="bold"
    )

    for clase in range(36):
        ax = axes.flat[clase]
        indices = np.flatnonzero(y == clase)

        if len(indices):
            matriz = X[indices[0]].reshape(8, 8)
            ax.imshow(
                matriz,
                cmap="binary",
                vmin=0,
                vmax=1,
                interpolation="nearest"
            )
            ax.set_title(
                f"{caracteres[clase]} | clase {clase}",
                fontsize=9,
                fontweight="bold"
            )
        else:
            ax.text(
                0.5, 0.5, "Sin muestras",
                ha="center", va="center"
            )
            ax.set_title(
                f"{caracteres[clase]} | clase {clase}",
                fontsize=9
            )

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 8, 1), minor=True)
        ax.grid(which="minor", color="gray", linewidth=0.35)
        ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(
        carpeta / "ejemplos_matrices_piloto_v1.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close(fig)

    # Distancia minima y frecuencia de empates.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    bins = np.arange(-0.5, 65.5, 1)
    axes[0].hist(distancias, bins=bins, edgecolor="black", linewidth=0.3)
    axes[0].set_title("Distancia mínima de Hamming")
    axes[0].set_xlabel("Bits diferentes (0 a 64)")
    axes[0].set_ylabel("Cantidad")
    axes[0].grid(axis="y", alpha=0.25)

    n_empate = int(np.sum(empates))
    n_sin_empate = int(len(empates) - n_empate)
    axes[1].bar(
        ["Sin empate", "Con empate"],
        [n_sin_empate, n_empate]
    )
    axes[1].set_title("Resolución de empates")
    axes[1].set_ylabel("Cantidad de matrices")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        carpeta / "distancias_y_empates_piloto_v1.png",
        dpi=180,
        bbox_inches="tight"
    )
    plt.close(fig)


# ---------------------------------------------------------------------
# GENERACION DEL PILOTO
# ---------------------------------------------------------------------

def generar_piloto(cantidad: int, semilla: int) -> None:
    if cantidad <= 0:
        raise ValueError("La cantidad debe ser mayor que cero.")

    inicio = time.perf_counter()
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("FASE B2 - DATASET PILOTO PARA LA CNN EMULADORA")
    print("=" * 76)
    print("Origen: matrices sinteticas generadas por software")
    print("No son capturas del hardware fisico.")
    print(f"Muestras solicitadas: {cantidad:,}")
    print(f"Semilla aleatoria: {semilla}")
    print(f"Directorio de salida: {CARPETA_SALIDA}")

    # Leer la memoria EPROM original como fuente de los 36 patrones.
    patrones = leer_memoria()
    comparador = Comparador()

    patrones_planos, etiquetas_patrones, patrones_ordenados = (
        validar_patrones(patrones)
    )

    direcciones_patrones = np.array(
        [int(p["direccion_real"]) for p in patrones_ordenados],
        dtype=np.uint16
    )
    caracteres = [
        str(p["caracter"]) for p in patrones_ordenados
    ]

    if not np.array_equal(
        patrones_planos,
        comparador.matrices.reshape(36, 64)[
            np.argsort(
                [int(p["direccion_real"]) for p in comparador.patrones],
                kind="stable"
            )
        ]
    ):
        raise RuntimeError(
            "Los patrones del lector y del comparador no coinciden."
        )

    # Verificar que las 36 matrices originales se reconocen a distancia cero.
    for patron in patrones_ordenados:
        resultado = comparador.comparar(
            np.asarray(patron["matriz"], dtype=np.uint8)
        )
        if (
            int(resultado["etiqueta"]) != int(patron["etiqueta"])
            or int(resultado["distancia"]) != 0
            or int(resultado["direccion_real"]) != int(patron["direccion_real"])
        ):
            raise RuntimeError(
                f"Falló la verificación del patrón original {patron['caracter']}."
            )

    print("\nFUENTE DE PATRONES: CORRECTA")
    print("Patrones originales:", len(patrones_ordenados))
    print("Orden de desempate: menor direccion real EPROM")
    print("Direccion fisica maxima:", int(np.max(direcciones_patrones)))

    rng = np.random.default_rng(semilla)

    # Arreglos del piloto. X se conserva como bits planos durante el cálculo.
    X_flat = np.empty((cantidad, NUM_BITS), dtype=np.uint8)
    y = np.empty(cantidad, dtype=np.uint8)
    direcciones = np.empty(cantidad, dtype=np.uint16)
    distancias_minimas = np.empty(cantidad, dtype=np.uint8)
    empates = np.empty(cantidad, dtype=bool)
    cantidad_ganadores = np.empty(cantidad, dtype=np.uint8)

    conteo_clases = np.zeros(36, dtype=np.int64)
    histograma_distancias = np.zeros(65, dtype=np.int64)
    histograma_ganadores = np.zeros(37, dtype=np.int64)

    print("\nGENERANDO MATRICES Y ETIQUETAS")
    generados = 0

    while generados < cantidad:
        bloque = min(TAMANO_BLOQUE, cantidad - generados)

        # Modelo de entrada: 64 bits independientes con P(1)=0.5.
        X_bloque = rng.integers(
            0, 2,
            size=(bloque, NUM_BITS),
            dtype=np.uint8
        )

        (
            y_bloque,
            dir_bloque,
            dist_bloque,
            empate_bloque,
            n_ganadores_bloque
        ) = calcular_etiquetas(
            X_bloque,
            patrones_planos,
            etiquetas_patrones,
            direcciones_patrones
        )

        tramo = slice(generados, generados + bloque)
        X_flat[tramo] = X_bloque
        y[tramo] = y_bloque
        direcciones[tramo] = dir_bloque
        distancias_minimas[tramo] = dist_bloque
        empates[tramo] = empate_bloque
        cantidad_ganadores[tramo] = n_ganadores_bloque

        conteo_clases += np.bincount(y_bloque, minlength=36)
        histograma_distancias += np.bincount(
            dist_bloque,
            minlength=65
        )
        histograma_ganadores += np.bincount(
            n_ganadores_bloque,
            minlength=37
        )

        generados += bloque
        porcentaje = generados / cantidad * 100
        print(
            f"\rProgreso: {generados:,}/{cantidad:,} ({porcentaje:6.2f}%)",
            end="",
            flush=True
        )

    print("\n\nGENERACION TERMINADA")

    # Empaquetar cada matriz 8x8 como 8 bytes, MSB primero.
    X_bytes = np.packbits(
        X_flat,
        axis=1,
        bitorder="big"
    )

    # Verificación de ida y vuelta del empaquetado.
    X_roundtrip = np.unpackbits(
        X_bytes,
        axis=1,
        bitorder="big"
    )
    if not np.array_equal(X_flat, X_roundtrip):
        raise RuntimeError("Falló la verificación de empaquetado de bits.")

    # BIN de 9 bytes: 8 bytes de matriz + 1 byte de etiqueta 0..35.
    registros_9 = np.empty((cantidad, 9), dtype=np.uint8)
    registros_9[:, :8] = X_bytes
    registros_9[:, 8] = y

    ruta_bin = CARPETA_SALIDA / NOMBRE_BIN
    registros_9.tofile(ruta_bin)

    # NPZ: incluye etiqueta y dirección física real por separado.
    X_tensor = X_flat.reshape(cantidad, 8, 8, 1)
    ruta_npz = CARPETA_SALIDA / NOMBRE_NPZ
    np.savez_compressed(
        ruta_npz,
        X=X_tensor,
        y=y,
        direccion_real=direcciones,
        distancia_minima=distancias_minimas,
        empate=empates,
        cantidad_ganadores=cantidad_ganadores
    )

    # Verificar duplicados de matrices de entrada.
    matrices_unicas = np.unique(X_bytes, axis=0).shape[0]
    duplicados = cantidad - matrices_unicas

    # Verificar el resultado vectorizado contra el comparador escalar.
    verificacion = verificar_con_comparador(
        comparador,
        X_flat,
        y,
        direcciones,
        cantidad=256
    )

    # Verificar que todas las etiquetas y direcciones guardadas corresponden.
    mapa = {
        int(p["etiqueta"]): int(p["direccion_real"])
        for p in patrones_ordenados
    }
    direcciones_desde_etiqueta = np.array(
        [mapa[int(et)] for et in y],
        dtype=np.uint16
    )
    if not np.array_equal(direcciones, direcciones_desde_etiqueta):
        raise RuntimeError(
            "Hay etiquetas que no corresponden con su direccion EPROM."
        )

    # CSV de inspección: matriz binaria + clase + dirección + distancia + empate.
    ruta_csv = CARPETA_SALIDA / NOMBRE_CSV
    mapa_caracter = {
        int(p["etiqueta"]): str(p["caracter"])
        for p in patrones_ordenados
    }

    with open(ruta_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id_muestra",
            "matriz_64_bits",
            "etiqueta_clase",
            "caracter",
            "direccion_codificada",
            "direccion_real_decimal",
            "direccion_real_hex",
            "distancia_hamming_minima",
            "empate",
            "cantidad_patrones_empatados"
        ])

        for i in range(cantidad):
            bits = "".join(str(int(v)) for v in X_flat[i])
            etiqueta = int(y[i])
            direccion = int(direcciones[i])

            writer.writerow([
                i,
                bits,
                etiqueta,
                mapa_caracter[etiqueta],
                etiqueta,
                direccion,
                f"0x{direccion:03X}",
                int(distancias_minimas[i]),
                bool(empates[i]),
                int(cantidad_ganadores[i])
            ])

    # CSV de distribución de clases.
    ruta_dist = CARPETA_SALIDA / NOMBRE_DISTRIBUCION
    with open(ruta_dist, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "etiqueta",
            "caracter",
            "direccion_real_decimal",
            "direccion_real_hex",
            "muestras",
            "porcentaje"
        ])

        for p in patrones_ordenados:
            etiqueta = int(p["etiqueta"])
            n = int(conteo_clases[etiqueta])
            writer.writerow([
                etiqueta,
                p["caracter"],
                int(p["direccion_real"]),
                p["direccion_hex"],
                n,
                round(n / cantidad * 100, 6)
            ])

    # Estadísticas del piloto.
    conteo_empates = int(np.sum(empates))
    porcentaje_empates = conteo_empates / cantidad * 100
    similitud_media = (
        1.0 - float(np.mean(distancias_minimas)) / NUM_BITS
    ) * 100

    distribucion = {}
    for p in patrones_ordenados:
        etiqueta = int(p["etiqueta"])
        distribucion[str(p["caracter"])] = {
            "etiqueta": etiqueta,
            "direccion_real_decimal": int(p["direccion_real"]),
            "direccion_real_hex": p["direccion_hex"],
            "muestras": int(conteo_clases[etiqueta]),
            "porcentaje": round(
                float(conteo_clases[etiqueta]) / cantidad * 100,
                6
            )
        }

    hist_dist = {
        str(i): int(v)
        for i, v in enumerate(histograma_distancias)
        if v > 0
    }
    hist_ganadores = {
        str(i): int(v)
        for i, v in enumerate(histograma_ganadores)
        if v > 0
    }

    guardar_graficos(
        CARPETA_SALIDA,
        caracteres,
        conteo_clases,
        X_tensor,
        y,
        distancias_minimas,
        empates
    )

    tiempo = time.perf_counter() - inicio

    # Confirmar tamaño exacto del BIN.
    bytes_esperados = cantidad * 9
    bytes_reales = ruta_bin.stat().st_size
    if bytes_reales != bytes_esperados:
        raise RuntimeError(
            f"Tamaño BIN incorrecto: {bytes_reales} != {bytes_esperados}"
        )

    metadatos = {
        "nombre": "Dataset piloto de la CNN emuladora",
        "version": "B2-piloto-v1",
        "estado": "PILOTO - pendiente de análisis antes del entrenamiento",
        "fecha_generacion": datetime.now().astimezone().isoformat(),
        "procedencia": {
            "tipo": "sintetico",
            "descripcion": (
                "Matrices aleatorias generadas por software y etiquetadas "
                "mediante el comparador matematico basado en distancia de Hamming."
            ),
            "capturado_de_hardware_fisico": False,
            "distribucion_entrada": (
                "64 bits Bernoulli independientes con P(1)=0.5"
            ),
            "semilla": int(semilla)
        },
        "referencia": {
            "archivo_memoria": ARCHIVO_MEMORIA.name,
            "sha256_memoria": sha256_archivo(ARCHIVO_MEMORIA),
            "numero_patrones": 36,
            "dimension_matriz": [8, 8],
            "bits_por_matriz": 64,
            "orden_bits": "MSB primero",
            "caracteres": "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        },
        "etiquetado": {
            "algoritmo": (
                "XOR bit a bit, suma de bits diferentes y seleccion del "
                "minimo de distancia de Hamming."
            ),
            "criterio_desempate": (
                "Seleccionar el patron empatado con menor direccion real EPROM."
            ),
            "formato_bin": (
                "9 bytes por registro: 8 bytes de matriz + 1 byte de etiqueta "
                "de clase (0..35). El ultimo byte NO es la direccion fisica."
            ),
            "direccion_fisica": (
                "Se conserva por separado como uint16 en el NPZ y como decimal/hex "
                "en el CSV."
            )
        },
        "cantidad_muestras": int(cantidad),
        "cantidad_matrices_unicas": int(matrices_unicas),
        "duplicados_de_entrada": int(duplicados),
        "bytes_por_registro_bin": 9,
        "tamano_bin_bytes": int(bytes_reales),
        "tamano_bin_esperado_bytes": int(bytes_esperados),
        "distancia_hamming_minima": {
            "media": float(np.mean(distancias_minimas)),
            "mediana": float(np.median(distancias_minimas)),
            "minima": int(np.min(distancias_minimas)),
            "maxima": int(np.max(distancias_minimas)),
            "similitud_media_por_bits": float(similitud_media),
            "histograma": hist_dist
        },
        "empates": {
            "cantidad": conteo_empates,
            "porcentaje": float(porcentaje_empates),
            "sin_empate": int(cantidad - conteo_empates),
            "histograma_numero_ganadores": hist_ganadores,
            "maximo_patrones_empatados": int(np.max(cantidad_ganadores))
        },
        "distribucion_clases": distribucion,
        "validacion": {
            "36_patrones_originales_reconocidos_a_distancia_cero": True,
            "comparacion_vectorizada_vs_comparador": verificacion,
            "empaquetado_8_bytes_verificado": True,
            "correspondencia_etiqueta_direccion_verificada": True,
            "tamano_bin_verificado": True
        },
        "archivos": {
            "npz": NOMBRE_NPZ,
            "bin_9_bytes": NOMBRE_BIN,
            "csv_muestras": NOMBRE_CSV,
            "csv_distribucion": NOMBRE_DISTRIBUCION,
            "grafico_distribucion": "distribucion_clases_piloto_v1.png",
            "grafico_ejemplos": "ejemplos_matrices_piloto_v1.png",
            "grafico_distancias_empates": "distancias_y_empates_piloto_v1.png"
        },
        "tiempo_generacion_segundos": float(tiempo)
    }

    ruta_json = CARPETA_SALIDA / NOMBRE_JSON
    guardar_json(ruta_json, metadatos)

    print("\n" + "=" * 76)
    print("RESUMEN DEL DATASET PILOTO")
    print("=" * 76)
    print(f"Matrices generadas:              {cantidad:,}")
    print(f"Matrices unicas:                 {matrices_unicas:,}")
    print(f"Duplicados:                      {duplicados:,}")
    print(
        f"Empates:                         {conteo_empates:,} "
        f"({porcentaje_empates:.3f}%)"
    )
    print(f"Maximo de patrones empatados:    {int(np.max(cantidad_ganadores))}")
    print(f"Distancia minima media:          {np.mean(distancias_minimas):.3f} bits")
    print(f"Similitud media:                 {similitud_media:.2f}%")
    print(f"Tiempo total:                    {tiempo:.2f} s")
    print(f"BIN:                             {bytes_reales:,} bytes")
    print(
        "Verificacion comparador:        "
        f"{verificacion['etiquetas_coincidentes']}/"
        f"{verificacion['muestras_contrastadas']}"
    )

    print("\nDISTRIBUCION POR CLASE")
    print("-" * 76)
    for p in patrones_ordenados:
        etiqueta = int(p["etiqueta"])
        n = int(conteo_clases[etiqueta])
        pct = n / cantidad * 100
        print(
            f"{p['caracter']:>2} | etiqueta {etiqueta:2d} | "
            f"EPROM {p['direccion_hex']:>5} | "
            f"{n:8,d} | {pct:7.3f}%"
        )

    print("\nARCHIVOS GENERADOS")
    print("-" * 76)
    for nombre in [
        NOMBRE_NPZ,
        NOMBRE_BIN,
        NOMBRE_CSV,
        NOMBRE_DISTRIBUCION,
        NOMBRE_JSON,
        "distribucion_clases_piloto_v1.png",
        "ejemplos_matrices_piloto_v1.png",
        "distancias_y_empates_piloto_v1.png"
    ]:
        print(CARPETA_SALIDA / nombre)

    print("\nFASE B2 - GENERACION PILOTO COMPLETADA")
    print("IMPORTANTE: analizar la distribucion antes de decidir el dataset definitivo.")


def main():
    parser = argparse.ArgumentParser(
        description="Genera el dataset piloto sintetico para la CNN emuladora."
    )
    parser.add_argument(
        "--cantidad",
        type=int,
        default=CANTIDAD_PREDETERMINADA,
        help="Cantidad de matrices. Por defecto: 100000."
    )
    parser.add_argument(
        "--semilla",
        type=int,
        default=SEMILLA_PREDETERMINADA,
        help="Semilla reproducible. Por defecto: 20261204."
    )
    args = parser.parse_args()

    generar_piloto(args.cantidad, args.semilla)


if __name__ == "__main__":
    main()
