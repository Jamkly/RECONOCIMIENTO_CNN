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


from .resultados_feria import ExhibitionCard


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
            QWidget#cameraPage, QWidget#cameraContent { background:#091323; }
            QWidget#cameraPage QLabel { color:#B6C9DF; background:transparent; }
            QWidget#cameraPage QLabel#pageTitle, QWidget#cameraPage QLabel#sectionTitle { color:#F8FAFC; }
            QWidget#cameraPage QFrame#panelCard { background:#13243B; border:1px solid #36516D; border-radius:12px; }
            QWidget#cameraPage QPushButton { background:#1769AA; color:white; border:1px solid #1769AA; border-radius:8px; padding:10px; font-weight:700; }
            QWidget#cameraPage QPushButton:hover { background:#2385C8; }
            QWidget#cameraPage QPushButton:disabled { background:#263A54; color:#8297AF; border-color:#36516D; }
            QWidget#cameraPage QPlainTextEdit, QWidget#cameraPage QLineEdit, QWidget#cameraPage QComboBox { background:#13243B; color:#E5EEF9; border:1px solid #36516D; padding:6px; }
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
        content.setObjectName("cameraContent")
        root = QVBoxLayout(content)
        root.setContentsMargins(28, 24, 28, 30)
        root.setSpacing(10)
        eyebrow=QLabel("06 / VISIÓN ARTIFICIAL + ELECTRÓNICA DIGITAL")
        eyebrow.setStyleSheet("color:#38BDF8;font-weight:800;")
        root.addWidget(eyebrow)
        root.addLayout(page_heading("De una fotografía a cuatro decisiones",
            "Selecciona una fotografía guardada y compara las redes neuronales con el circuito físico."))
        self.pipeline=QLabel("01  FOTOGRAFÍA     →     02  BINARIZACIÓN     →     03  MATRIZ DE 64 BITS     →     04  RECONOCIMIENTO")
        self.pipeline.setWordWrap(True)
        self.pipeline.setStyleSheet("background:#13243B;color:#7DD3FC;border:1px solid #36516D;border-radius:10px;padding:14px;font-weight:800;")
        root.addWidget(self.pipeline)
        self.archivo = QLabel("Sin imagen seleccionada")
        self.archivo.setWordWrap(True)
        self.abrir = QPushButton("Seleccionar y procesar imagen")
        self.abrir.clicked.connect(self.seleccionar)
        root.addWidget(self.abrir)
        root.addWidget(self.archivo)
        vistas = QHBoxLayout()
        self.imagenes = []
        for nombre in ("01 · Fotografía original", "02 · Imagen binarizada", "03 · Matriz 8×8"):
            card = make_card(object_name="panelCard")
            layout = QVBoxLayout(card)
            layout.addWidget(section_title(nombre))
            label = QLabel("Sin imagen")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(140, 220)
            layout.addWidget(label)
            self.imagenes.append(label)
            vistas.addWidget(card, 1)
        root.addLayout(vistas)
        self.bytes_label = QLabel("Bytes: —")
        self.bytes_label.setWordWrap(True)
        self.bytes_label.setStyleSheet("background:#13243B;color:#7DD3FC;border-radius:8px;padding:12px;font-family:Consolas;font-size:15px;")
        root.addWidget(self.bytes_label)
        root.addWidget(section_title("Conexión con el circuito físico · opcional"))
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
        for i, (nombre, color) in enumerate(zip(("COMPACTA", "PROFUNDA", "EMULADORA", "FÍSICO"), ("#60A5FA", "#2DD4BF", "#A78BFA", "#FBBF24"))):
            card = ExhibitionCard(nombre, color, physical=nombre == "FÍSICO")
            self.resultados[nombre] = card
            grid.addWidget(card, i // 2, i % 2)
        root.addLayout(grid)
        self.comparacion = QLabel("Comparación pendiente")
        self.comparacion.setWordWrap(True)
        self.comparacion.setStyleSheet("background:#13243B; color:#7DD3FC; border:1px solid #36516D; border-radius:9px; padding:12px; font-weight:800;")
        root.addWidget(self.comparacion)
        self.predicciones = None
        self.respuesta = None
        self.log_toggle=QPushButton("Mostrar registro técnico")
        root.addWidget(self.log_toggle)
        self.registro = QPlainTextEdit()
        self.registro.setReadOnly(True)
        self.registro.setMaximumHeight(100)
        root.addWidget(self.registro)
        self.registro.hide()
        self.log_toggle.clicked.connect(self.toggle_log)
        root.addStretch()
        scroll.setWidget(content)
        self.refrescar()
        self.botones()
        QApplication.instance().installEventFilter(self)

    def toggle_log(self):
        visible=self.registro.isHidden()
        self.registro.setVisible(visible)
        self.log_toggle.setText("Ocultar registro técnico" if visible else "Mostrar registro técnico")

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
        self.estado.setText("Arduino conectado · circuito disponible" if conectado else "Arduino desconectado · las tres CNN siguen disponibles")
        self.estado.setStyleSheet("color:"+("#34D399" if conectado else "#FBBF24")+";font-weight:700;")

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
        self.registro.show()
        self.log_toggle.setText("Ocultar registro técnico")
        if self.accion == "imagen":
            for label in self.imagenes:
                label.setText("Error de procesamiento")
        elif self.accion == "hardware":
            self.resultados["FÍSICO"].clear("ERROR DE COMUNICACIÓN")

    def seleccionar(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Seleccionar fotografía", "",
            "Imágenes (*.png *.jpg *.jpeg *.bmp)")
        if not ruta:
            return
        self.archivo.setText(ruta)
        self.matriz = None
        self.predicciones = self.respuesta = None
        for label in self.resultados.values():
            label.clear()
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
            self.resultados[nombre].clear()
        self.comparar()
        self.iniciar("cnn", lambda: ModelRuntime.predict_all(matriz))

    def enviar_matriz(self):
        matriz = self.matriz.copy()
        self.respuesta = None
        self.resultados["FÍSICO"].clear("ESPERANDO RESPUESTA")
        self.comparar()
        self.iniciar("hardware", lambda: self.hardware.enviar(matriz))

    def mostrar_imagen(self, label, array, matriz=False):
        array = np.ascontiguousarray(array, dtype=np.uint8)
        h, w = array.shape[:2]
        formato = QImage.Format.Format_RGB888 if array.ndim == 3 else QImage.Format.Format_Grayscale8
        image = QImage(array.data, w, h, array.strides[0], formato).copy()
        label.setPixmap(QPixmap.fromImage(image).scaled(280, 220,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation if matriz else Qt.TransformationMode.SmoothTransformation))

    def recibir(self, resultado):
        if self.accion == "imagen":
            self.matriz = resultado.matriz.copy()
            self.mostrar_imagen(self.imagenes[0], resultado.original_rgb)
            self.mostrar_imagen(self.imagenes[1], resultado.binarizada)
            from PySide6.QtGui import QPainter, QColor
            from PySide6.QtCore import QRectF
            pix=QPixmap(224,224)
            pix.fill(QColor("#13243B"))
            painter=QPainter(pix)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            for r in range(8):
                for col in range(8):
                    bit=int(self.matriz[r,col])
                    rect=QRectF(col*28+2,r*28+2,24,24)
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor("#38BDF8" if bit else "#1C3048"))
                    painter.drawRoundedRect(rect,4,4)
                    painter.setPen(QColor("#091323" if bit else "#B6C9DF"))
                    painter.drawText(rect,Qt.AlignmentFlag.AlignCenter,str(bit))
            painter.end()
            self.imagenes[2].setPixmap(pix)
            self.bytes_label.setText(f"64 bits · {int(self.matriz.sum())} activos · 8 bytes MSB FIRST (HEX): " + " ".join(f"{b:02X}" for b in matriz_a_bytes(self.matriz)))
        elif self.accion == "cnn":
            self.predicciones = resultado
            for nombre in ("COMPACTA", "PROFUNDA", "EMULADORA"):
                self.resultados[nombre].set_result(resultado[nombre])
        elif self.accion == "hardware":
            self.respuesta = resultado
            self.resultados["FÍSICO"].set_physical(resultado)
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
