"""Procesamiento de fotografías según APLICACION_10_SUPER_BIEN.py."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ResultadoVision:
    original_rgb: np.ndarray
    binarizada: np.ndarray
    recorte: np.ndarray
    lienzo: np.ndarray
    imagen_8x8: np.ndarray
    matriz: np.ndarray


def procesar_imagen(ruta: str | Path) -> ResultadoVision:
    """Carga una fotografía y devuelve sus etapas y matriz binaria 8x8."""
    # imdecode permite rutas Windows con caracteres Unicode.
    imagen = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
    if imagen is None:
        raise ValueError("No se pudo cargar la imagen.")
    original_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    suavizada = cv2.GaussianBlur(gris, (5, 5), 0)
    binarizada = cv2.adaptiveThreshold(
        suavizada, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 10
    )
    cantidad, etiquetas, estadisticas, _ = cv2.connectedComponentsWithStats(
        255 - binarizada, connectivity=8
    )
    if cantidad <= 1:
        raise ValueError("No se detectaron trazos en la imagen.")
    principal = np.argmax(estadisticas[1:, cv2.CC_STAT_AREA]) + 1
    mascara = np.where(etiquetas == principal, 0, 255).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(cv2.findNonZero(255 - mascara))
    recorte = mascara[y:y+h, x:x+w]
    alto, ancho = recorte.shape
    lado = max(alto, ancho)
    lado += 2 * max(2, int(lado * 0.10))
    lienzo = np.full((lado, lado), 255, dtype=np.uint8)
    pos_x, pos_y = (lado - ancho) // 2, (lado - alto) // 2
    lienzo[pos_y:pos_y+alto, pos_x:pos_x+ancho] = recorte
    imagen_8x8 = cv2.resize(lienzo, (8, 8), interpolation=cv2.INTER_AREA)
    matriz = (imagen_8x8 < 220).astype(np.uint8)
    return ResultadoVision(original_rgb, binarizada, recorte, lienzo, imagen_8x8, matriz)


def matriz_a_bytes(matriz: np.ndarray) -> bytes:
    """Una fila por byte, columna cero como bit más significativo."""
    matriz = np.asarray(matriz)
    if matriz.shape != (8, 8) or not np.isin(matriz, [0, 1]).all():
        raise ValueError("Se requiere una matriz binaria de 8x8.")
    return np.packbits(matriz.astype(np.uint8), axis=1, bitorder="big").tobytes()
