"""Monitor serial + CNN 8x8. Python 3.12, pyserial, numpy, tensorflow.

El protocolo del emisor no se puede inferir de MonitorCOM. Selecciona modo
MONITOR, ASCII10 (0 + 8 bits ASCII + 1), o BIN8 (8 bytes crudos por matriz).
"""
import json
import time
from pathlib import Path

import numpy as np
import serial
from serial.tools import list_ports
import tensorflow as tf

BASE = Path(__file__).resolve().parent
MODELO = BASE / 'modelos' / 'cnn_caracteres.keras'
ETIQUETAS = BASE / 'dataset' / 'etiquetas.json'


def elegir_puerto():
    puertos = list(list_ports.comports())
    print('\nPUERTOS DISPONIBLES:')
    for p in puertos:
        print(f'  {p.device}: {p.description}')
    if not puertos:
        print('  (No se detectaron puertos COM)')
    return input('Puerto a abrir (ej. COM5): ').strip().upper()


def reconocer(filas, modelo, etiquetas):
    matriz = np.asarray(filas, dtype=np.float32).reshape(8, 8)
    entrada = matriz.reshape(1, 8, 8, 1)
    probabilidades = modelo(entrada, training=False).numpy()[0]
    indices = np.argsort(probabilidades)[-3:][::-1]
    print('\n' + '=' * 42)
    print('MATRIZ COMPLETA:')
    for fila in matriz.astype(int):
        print(' '.join(map(str, fila)))
    print('PREDICCIONES CNN (datos de entrada):')
    for i in indices:
        print(f'  {etiquetas[str(int(i))]!r}: {100 * probabilidades[i]:.2f}%')
    print('=' * 42 + '\n')


def main():
    print('MONITOR SERIAL + CNN 8x8')
    puerto = elegir_puerto()
    if not puerto:
        print('No se selecciono un puerto.'); return
    baudios = int(input('Baudios [9600]: ').strip() or '9600')
    bits = int(input('Bits de datos [8]: ').strip() or '8')
    paridad = (input('Paridad N/E/O/M/S [N]: ').strip().upper() or 'N')
    parada = float(input('Bits de parada 1/1.5/2 [1]: ').strip() or '1')
    print('\nModos:')
    print('  1 = MONITOR: solo bytes crudos HEX + ASCII (recomendado primero)')
    print('  2 = ASCII10: busca tramas 0 + ocho caracteres 0/1 + 1')
    print('  3 = BIN8: cada 8 bytes son 8 filas de 8 bits (solo si el emisor usa este protocolo)')
    modo = (input('Modo [1]: ').strip() or '1')
    if modo not in ('1', '2', '3'):
        raise ValueError('Modo no valido')

    modelo = etiquetas = None
    if modo != '1':
        print('Cargando CNN...')
        modelo = tf.keras.models.load_model(MODELO)
        with open(ETIQUETAS, encoding='utf-8') as f:
            etiquetas = json.load(f)

    filas = []
    pendiente = bytearray()
    total = 0
    ultimo = time.monotonic()
    print('\nAbriendo puerto. Cierra MonitorCOM antes: solo una app puede usarlo.')
    with serial.Serial(port=puerto, baudrate=baudios, bytesize=bits,
                       parity=paridad, stopbits=parada, timeout=0.1) as s:
        print(f'CONECTADO a {s.port} | {s.baudrate} baudios | {bits}{paridad}{parada}')
        print('Esperando bytes... Ctrl+C para detener.\n')
        with open(BASE / 'captura_serial.bin', 'wb') as log:
            while True:
                bloque = s.read(min(max(s.in_waiting, 1), 8192))
                if not bloque:
                    if time.monotonic() - ultimo >= 5:
                        print(f'[Sin nuevos bytes en 5 s; total recibido: {total}]')
                        ultimo = time.monotonic()
                    continue
                ultimo = time.monotonic()
                total += len(bloque)
                log.write(bloque)
                log.flush()
                vista = ''.join(chr(b) if 32 <= b <= 126 else '.' for b in bloque[:80])
                print(f'RX {len(bloque)} B | total={total} | HEX: {bloque[:80].hex(" ")} | ASCII: {vista}' +
                      (' ...' if len(bloque) > 80 else ''))
                if modo == '1':
                    continue
                pendiente.extend(bloque)
                if modo == '2':
                    # El inicio/fin 0/1 son caracteres ASCII del protocolo de aplicación,
                    # no los bits de start/stop propios de UART.
                    while True:
                        # Elimina separadores CR/LF/espacios solo entre tramas.
                        while pendiente and pendiente[0] in b'\r\n\t ':
                            del pendiente[0]
                        if len(pendiente) < 10:
                            break
                        candidato = bytes(pendiente[:10])
                        if (candidato[0:1] == b'0' and candidato[9:10] == b'1'
                                and all(b in (48, 49) for b in candidato[1:9])):
                            filas.append([b - 48 for b in candidato[1:9]])
                            del pendiente[:10]
                        else:
                            del pendiente[0]  # resíncroniza buscando la siguiente trama
                        if len(filas) == 8:
                            reconocer(filas, modelo, etiquetas)
                            filas.clear()
                else:  # modo 3: 8 bytes, un byte por fila
                    while len(pendiente) >= 8:
                        bloque8 = bytes(pendiente[:8])
                        del pendiente[:8]
                        filas8 = [[(b >> (7 - k)) & 1 for k in range(8)] for b in bloque8]
                        reconocer(filas8, modelo, etiquetas)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nRecepcion detenida.')
    except (serial.SerialException, OSError, ValueError) as e:
        print(f'ERROR: {e}')
