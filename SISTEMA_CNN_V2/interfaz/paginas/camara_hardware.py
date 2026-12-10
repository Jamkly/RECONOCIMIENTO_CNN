from __future__ import annotations

from PySide6.QtCore import Qt, QThread, Signal, QEvent
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QFrame, QScrollArea, QPushButton, QFileDialog, QComboBox, QPlainTextEdit
)
import numpy as np

from .componentes import make_card, page_heading, section_title
from ..servicios.vision import procesar_imagen, matriz_a_bytes
from ..servicios.modelos import ModelRuntime
from ..servicios.hardware import HardwareRuntime, puertos_disponibles


class Trabajo(QThread):
    resultado = Signal(object)
    error = Signal(str)

    def __init__(self, funcion, parent):
        super().__init__(parent)
        self.funcion = funcion

    def run(self):
        try:
            self.resultado.emit(self.funcion())
        except Exception as exc:
            self.error.emit(f"{type(exc).__name__}: {exc}")


class CamaraHardwarePage(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("cameraPage")
        self.setStyleSheet("""
            QWidget#cameraPage QLabel { color: #33445B; }
            QWidget#cameraPage QLabel#pageTitle { color: #142238; }
            QWidget#cameraPage QLabel#pageSubtitle { color: #718096; }
            QWidget#cameraPage QLabel#sectionTitle { color: #1C2D43; }
            QWidget#cameraPage QFrame#panelCard { background: white; border: 1px solid #DCE5EF; border-radius: 12px; }
            QWidget#cameraPage QPushButton { background: #1769AA; color: white; border: 1px solid #1769AA; border-radius: 8px; padding: 9px 12px; font-weight: 700; }
            QWidget#cameraPage QPushButton:hover { background: #12598F; }
            QWidget#cameraPage QPushButton:disabled { background: #E3E9F0; color: #64748B; border-color: #D3DDE8; }
            QWidget#cameraPage QPlainTextEdit, QWidget#cameraPage QLineEdit { background: white; color: #26384F; border: 1px solid #DCE5EF; }
        """)
        self.hardware = HardwareRuntime()
        self.matriz = None
        self.trabajo = None
        self.accion = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        content = QWidget()
        content.setObjectName("pageContent")
        root = QVBoxLayout(content)
        root.setContentsMargins(28, 24, 28, 30)
        root.setSpacing(10)
        root.addLayout(page_heading("Cámara y hardware",
            "Procesamiento de fotografías y comparación de las tres CNN con el circuito físico."))
        self.archivo = QLabel("Sin imagen seleccionada")
        self.archivo.setWordWrap(True)
        self.abrir = QPushButton("Seleccionar y procesar imagen")
        self.abrir.clicked.connect(self.seleccionar)
        root.addWidget(self.abrir)
        root.addWidget(self.archivo)
        vistas = QHBoxLayout()
        self.imagenes = []
        for nombre in ("Imagen original", "Imagen binarizada", "Matriz 8×8"):
            card = make_card(object_name="panelCard")
            layout = QVBoxLayout(card)
            layout.addWidget(section_title(nombre))
            label = QLabel("Sin imagen")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(140, 160)
            layout.addWidget(label)
            self.imagenes.append(label)
            vistas.addWidget(card, 1)
        root.addLayout(vistas)
        self.bytes_label = QLabel("Bytes: —")
        self.bytes_label.setWordWrap(True)
        root.addWidget(self.bytes_label)
        root.addWidget(section_title("Comunicación física"))
        controles = QHBoxLayout()
        self.puerto = QComboBox()
        self.puerto.setEditable(True)
        self.actualizar = QPushButton("Actualizar puertos")
        self.conectar = QPushButton("Conectar Arduino")
        self.desconectar = QPushButton("Desconectar")
        for w in (self.puerto, self.actualizar, self.conectar, self.desconectar):
            controles.addWidget(w)
        root.addLayout(controles)
        self.estado = QLabel("Arduino desconectado")
        root.addWidget(self.estado)
        self.actualizar.clicked.connect(self.refrescar)
        self.conectar.clicked.connect(self.abrir_puerto)
        self.desconectar.clicked.connect(lambda: self.iniciar("desconectar", self.hardware.desconectar))
        acciones = QHBoxLayout()
        self.inferir = QPushButton("Ejecutar las 3 CNN")
        self.enviar = QPushButton("Enviar al hardware")
        self.inferir.clicked.connect(self.predecir)
        self.enviar.clicked.connect(self.enviar_matriz)
        acciones.addWidget(self.inferir)
        acciones.addWidget(self.enviar)
        root.addLayout(acciones)
        root.addWidget(section_title("Resultados de reconocimiento"))
        grid = QGridLayout()
        self.resultados = {}
        for i, nombre in enumerate(("COMPACTA", "PROFUNDA", "EMULADORA", "FÍSICO")):
            card = make_card(object_name="panelCard")
            layout = QVBoxLayout(card)
            layout.addWidget(section_title(nombre))
            label = QLabel("Sin resultado")
            label.setWordWrap(True)
            label.setMinimumHeight(65)
            layout.addWidget(label)
            self.resultados[nombre] = label
            grid.addWidget(card, i // 2, i % 2)
        root.addLayout(grid)
        self.comparacion = QLabel("Comparación pendiente")
        self.comparacion.setWordWrap(True)
        root.addWidget(self.comparacion)
        self.predicciones = None
        self.respuesta = None
        root.addWidget(section_title("Registro de operaciones"))
        self.registro = QPlainTextEdit()
        self.registro.setReadOnly(True)
        self.registro.setMaximumHeight(100)
        root.addWidget(self.registro)
        root.addStretch()
        scroll.setWidget(content)
        self.refrescar()
        self.botones()
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, obj, event):
        if obj is self.window() and event.type() == QEvent.Type.Close:
            if self.trabajo is not None:
                self.registro.appendPlainText("Espere a que termine la operación antes de cerrar.")
                event.ignore()
                return True
            try:
                self.hardware.desconectar()
            except Exception as exc:
                self.registro.appendPlainText(str(exc))
        return super().eventFilter(obj, event)

    def refrescar(self):
        actual = self.puerto.currentText()
        self.puerto.clear()
        try:
            self.puerto.addItems(puertos_disponibles())
        except Exception as exc:
            self.registro.appendPlainText(str(exc))
        if actual:
            self.puerto.setEditText(actual)
        elif not self.puerto.count():
            self.puerto.setEditText("COM3")

    def botones(self):
        libre = self.trabajo is None
        conectado = self.hardware.board is not None
        self.abrir.setEnabled(libre)
        self.actualizar.setEnabled(libre and not conectado)
        self.puerto.setEnabled(libre and not conectado)
        self.conectar.setEnabled(libre and not conectado)
        self.desconectar.setEnabled(libre and conectado)
        self.inferir.setEnabled(libre and self.matriz is not None)
        self.enviar.setEnabled(libre and conectado and self.matriz is not None)
        self.estado.setText("Arduino conectado" if conectado else "Arduino desconectado")

    def iniciar(self, accion, funcion):
        if self.trabajo is not None:
            return
        self.accion = accion
        self.trabajo = Trabajo(funcion, self)
        self.trabajo.resultado.connect(self.recibir)
        self.trabajo.error.connect(self.fallo)
        self.trabajo.finished.connect(self.terminar)
        self.registro.appendPlainText(f"Iniciando: {accion}")
        self.botones()
        self.trabajo.start()

    def terminar(self):
        self.trabajo.deleteLater()
        self.trabajo = None
        self.botones()

    def fallo(self, mensaje):
        self.registro.appendPlainText(mensaje)
        if self.accion == "imagen":
            for label in self.imagenes:
                label.setText("Error de procesamiento")
        elif self.accion == "hardware":
            self.resultados["FÍSICO"].setText("Error de comunicación")

    def seleccionar(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Seleccionar fotografía", "",
            "Imágenes (*.png *.jpg *.jpeg *.bmp)")
        if not ruta:
            return
        self.archivo.setText(ruta)
        self.matriz = None
        self.predicciones = self.respuesta = None
        for label in self.resultados.values():
            label.setText("Sin resultado")
        for label in self.imagenes:
            label.clear()
            label.setText("Procesando...")
        self.bytes_label.setText("Bytes: —")
        self.comparar()
        self.iniciar("imagen", lambda: procesar_imagen(ruta))

    def abrir_puerto(self):
        puerto = self.puerto.currentText().strip()
        if puerto:
            self.iniciar("conectar", lambda: self.hardware.conectar(puerto))

    def predecir(self):
        matriz = self.matriz.copy()
        self.predicciones = None
        for nombre in ("COMPACTA", "PROFUNDA", "EMULADORA"):
            self.resultados[nombre].setText("Sin resultado")
        self.comparar()
        self.iniciar("cnn", lambda: ModelRuntime.predict_all(matriz))

    def enviar_matriz(self):
        matriz = self.matriz.copy()
        self.respuesta = None
        self.resultados["FÍSICO"].setText("Esperando respuesta")
        self.comparar()
        self.iniciar("hardware", lambda: self.hardware.enviar(matriz))

    def mostrar_imagen(self, label, array, matriz=False):
        array = np.ascontiguousarray(array, dtype=np.uint8)
        h, w = array.shape[:2]
        formato = QImage.Format.Format_RGB888 if array.ndim == 3 else QImage.Format.Format_Grayscale8
        image = QImage(array.data, w, h, array.strides[0], formato).copy()
        label.setPixmap(QPixmap.fromImage(image).scaled(220, 160,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation if matriz else Qt.TransformationMode.SmoothTransformation))

    def recibir(self, resultado):
        if self.accion == "imagen":
            self.matriz = resultado.matriz.copy()
            self.mostrar_imagen(self.imagenes[0], resultado.original_rgb)
            self.mostrar_imagen(self.imagenes[1], resultado.binarizada)
            self.mostrar_imagen(self.imagenes[2], (1 - self.matriz) * 255, True)
            self.bytes_label.setText("Bytes MSBFIRST: " + " ".join(f"{b:02X}" for b in matriz_a_bytes(self.matriz)))
        elif self.accion == "cnn":
            self.predicciones = resultado
            for nombre in ("COMPACTA", "PROFUNDA", "EMULADORA"):
                self.resultados[nombre].setText("\n".join(
                    f"{p['character']} · EPROM {p['address']} · {p['probability']:.2%}"
                    for p in resultado[nombre]))
        elif self.accion == "hardware":
            self.respuesta = resultado
            self.resultados["FÍSICO"].setText(
                f"Carácter: {resultado.caracter or 'Sin asignación'}\n"
                f"Código: {resultado.direccion_codificada} ({resultado.bits})\n"
                f"EPROM: {resultado.direccion_real if resultado.direccion_real is not None else '—'}")
        self.comparar()
        self.registro.appendPlainText(f"Finalizado: {self.accion}")

    def comparar(self):
        if self.predicciones is None:
            self.comparacion.setText("Comparación pendiente de inferencia CNN.")
            return
        texto = "Las tres CNN coinciden." if self.predicciones["coinciden_todas"] else "Las tres CNN no coinciden."
        if self.respuesta is None:
            texto += " Sin respuesta física."
        elif self.respuesta.direccion_real is None:
            texto += " Dirección física sin asignación."
        else:
            iguales = [n for n in ("COMPACTA", "PROFUNDA", "EMULADORA")
                       if self.predicciones[n][0]["address"] == self.respuesta.direccion_real]
            texto += " Coinciden con hardware: " + (", ".join(iguales) or "ninguna CNN")
        self.comparacion.setText(texto)
