"""Protocolo físico basado en APLICACION_10_SUPER_BIEN.py.
Invocar operaciones bloqueantes desde un trabajador, no desde el hilo Qt.
"""
import json
import math
import threading
import time
from pathlib import Path
from dataclasses import dataclass

from .vision import matriz_a_bytes


@dataclass(frozen=True)
class RespuestaHardware:
    direccion_codificada: int
    direccion_real: int | None
    caracter: str | None
    bits: str


def puertos_disponibles():
    from serial.tools import list_ports
    return [p.device for p in list_ports.comports()]


def interpretar_direccion(codigo):
    if not isinstance(codigo, int) or not 0 <= codigo <= 63:
        raise ValueError("Dirección de seis bits inválida.")
    ruta = Path(__file__).resolve().parents[2] / "memoria" / "patrones.json"
    with ruta.open(encoding="utf-8") as archivo:
        patrones = json.load(archivo)["patrones"]
    patron = next((p for p in patrones if p["direccion_codificada"] == codigo), None)
    return RespuestaHardware(codigo, patron["direccion_real"] if patron else None,
                             patron["caracter"] if patron else None, format(codigo, "06b"))


class HardwareRuntime:
    def __init__(self):
        self.board = None
        self._operacion = threading.RLock()
        self._lock = threading.Lock()
        self._evento = threading.Event()
        self._analog = [None] * 6
        self._np1 = None
        self._esperando = False

    def _guardar(self, i, valor):
        with self._lock:
            self._analog[i] = valor

    def _cambio_np1(self, estado):
        if estado is None:
            return
        with self._lock:
            actual = bool(estado)
            if self._esperando and self._np1 is True and not actual:
                self._esperando = False
                self._evento.set()
            self._np1 = actual

    def conectar(self, puerto):
        from pyfirmata2 import Arduino
        with self._operacion:
            if self.board is not None:
                raise RuntimeError("Arduino ya conectado.")
            with self._lock:
                self._analog = [None] * 6
                self._np1 = None
                self._esperando = False
                self._evento.clear()
            self.board = Arduino(puerto)
            try:
                b = self.board
                b.samplingOn(10)
                time.sleep(0.3)
                self.direccion = [b.get_pin(f"d:{n}:o") for n in (2, 3, 4)]
                self.we = b.get_pin("d:5:o")
                self.shift = b.get_pin("d:6:o")
                self.latch = b.get_pin("d:7:o")
                self.data = b.get_pin("d:8:o")
                self.reset = b.get_pin("d:10:o")
                self.inicio = b.get_pin("d:11:o")
                self.np1 = b.get_pin("d:12:u")
                self.entradas = [b.get_pin(f"a:{n}:i") for n in range(6)]
                for i, pin in enumerate(self.entradas):
                    pin.register_callback(lambda valor, i=i: self._guardar(i, valor))
                    pin.enable_reporting()
                self.np1.register_callback(self._cambio_np1)
                self.np1.enable_reporting()
                for pin in [self.we, self.inicio, self.shift, self.latch, self.data, *self.direccion]:
                    pin.write(0)
                self.reset.write(1)
            except Exception:
                self.desconectar()
                raise

    def desconectar(self):
        with self._operacion:
            board, self.board = self.board, None
            if board is not None:
                board.exit()

    def enviar(self, matriz):
        datos = matriz_a_bytes(matriz)
        with self._operacion:
            if self.board is None:
                raise RuntimeError("Arduino no conectado.")
            try:
                self.reset.write(1)
                time.sleep(0.02)
                self.reset.write(0)
                time.sleep(0.05)
                self.reset.write(1)
                for address, valor in enumerate(datos):
                    for i, pin in enumerate(self.direccion):
                        pin.write((address >> i) & 1)
                    for i in range(7, -1, -1):
                        self.shift.write(0)
                        self.data.write((valor >> i) & 1)
                        self.shift.write(1)
                        self.shift.write(0)
                    self.latch.write(0)
                    self.latch.write(1)
                    self.latch.write(0)
                    time.sleep(0.01)
                    self.we.write(1)
                    time.sleep(0.01)
                    self.we.write(0)
                    time.sleep(0.01)
                for pin in self.direccion:
                    pin.write(0)
                with self._lock:
                    self._evento.clear()
                    self._analog = [None] * 6
                    self._esperando = True
                self.inicio.write(1)
                time.sleep(0.5)
                self.inicio.write(0)
                if not self._evento.wait(3.0):
                    raise TimeoutError("No se detectó el flanco de bajada NP1.")
                time.sleep(0.02)
                with self._lock:
                    valores = self._analog.copy()
                if any(v is None or not math.isfinite(v) or not 0 <= v <= 1 for v in valores):
                    raise RuntimeError("Lecturas analógicas incompletas o inválidas.")
                codigo = sum(int(v > 0.5) << i for i, v in enumerate(valores))
                return interpretar_direccion(codigo)
            finally:
                with self._lock:
                    self._esperando = False
                self.we.write(0)
                self.inicio.write(0)
