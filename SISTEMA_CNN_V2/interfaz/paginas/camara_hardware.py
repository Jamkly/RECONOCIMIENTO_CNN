from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QFrame, QScrollArea
)

from .componentes import make_card, page_heading, section_title


class CamaraHardwarePage(QWidget):
    """Espacio reservado para integrar el algoritmo de cámara y el hardware."""

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        content = QWidget()
        content.setObjectName("pageContent")
        root = QVBoxLayout(content)
        root.setContentsMargins(28, 24, 28, 30)
        root.setSpacing(16)
        root.addLayout(page_heading(
            "Cámara y hardware",
            "Módulo reservado para recibir la matriz 8×8 generada por el sistema de visión y mostrar la respuesta del comparador físico."
        ))

        status = make_card(object_name="heroCard")
        status_layout = QVBoxLayout(status)
        status_layout.setContentsMargins(22, 20, 22, 20)
        eyebrow = QLabel("INTEGRACIÓN EXTERNA · EN PREPARACIÓN")
        eyebrow.setObjectName("eyebrow")
        title = QLabel("De la imagen al resultado físico")
        title.setObjectName("heroTitle")
        title.setWordWrap(True)
        detail = QLabel(
            "El algoritmo desarrollado por el equipo capturará un carácter, lo convertirá "
            "en una matriz binaria de 8×8 y permitirá enviar esa misma entrada al sistema "
            "de reconocimiento y al hardware. Esta pestaña se habilitará cuando se defina "
            "y pruebe el formato de intercambio."
        )
        detail.setObjectName("heroDescription")
        detail.setWordWrap(True)
        status_layout.addWidget(eyebrow)
        status_layout.addWidget(title)
        status_layout.addWidget(detail)
        root.addWidget(status)

        root.addWidget(section_title("Etapas previstas de integración"))
        stages = [
            ("01", "Captura de cámara", "Recibir la imagen del carácter desde el módulo desarrollado por el equipo."),
            ("02", "Conversión a 8×8", "Verificar binarización, orientación, polaridad y orden de los 64 bits."),
            ("03", "Predicción CNN", "Enviar exactamente la misma matriz a las CNN y mostrar sus resultados."),
            ("04", "Arduino y comparador", "Recibir la dirección real que devuelva el hardware mediante el protocolo acordado."),
        ]
        grid = QGridLayout()
        grid.setSpacing(11)
        for index, (number, name, description) in enumerate(stages):
            card = make_card(object_name="stageCard")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(15, 13, 15, 13)
            num = QLabel(number)
            num.setObjectName("stageNumber")
            heading = QLabel(name)
            heading.setObjectName("definitionTerm")
            heading.setWordWrap(True)
            body = QLabel(description)
            body.setObjectName("definitionText")
            body.setWordWrap(True)
            layout.addWidget(num)
            layout.addWidget(heading)
            layout.addWidget(body)
            grid.addWidget(card, index // 2, index % 2)
        root.addLayout(grid)

        root.addWidget(section_title("Paneles que se habilitarán al integrar el equipo"))
        panels = QGridLayout()
        panels.setSpacing(12)
        panel_specs = [
            ("Vista de cámara", "Aquí aparecerá la imagen capturada y el carácter detectado."),
            ("Matriz recibida 8×8", "Aquí se visualizarán los 64 bits entregados por el algoritmo de visión."),
            ("Comunicación", "Aquí se mostrará el estado del protocolo y el envío/recepción de datos."),
            ("Respuesta física", "Aquí se mostrará la dirección devuelta por Arduino y el comparador."),
        ]
        for index, (name, description) in enumerate(panel_specs):
            card = make_card(object_name="placeholderPanel")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(15, 13, 15, 13)
            heading = QLabel(name)
            heading.setObjectName("sectionTitle")
            body = QLabel(description)
            body.setObjectName("bodyText")
            body.setWordWrap(True)
            pending = QLabel("PENDIENTE DE INTEGRACIÓN")
            pending.setObjectName("smallPill")
            layout.addWidget(heading)
            layout.addWidget(body)
            layout.addStretch()
            layout.addWidget(pending, alignment=Qt.AlignmentFlag.AlignLeft)
            panels.addWidget(card, index // 2, index % 2)
        root.addLayout(panels)

        note = make_card(object_name="warningCard")
        note_layout = QVBoxLayout(note)
        note_layout.setContentsMargins(15, 12, 15, 12)
        note_layout.addWidget(section_title("Condición antes de activar la comunicación"))
        note_text = QLabel(
            "No se abrirá ningún puerto serial ni se enviarán comandos al Arduino desde esta versión. "
            "Primero se necesita el protocolo acordado, el formato exacto de los 64 bits, "
            "la representación de la dirección y una prueba de comunicación independiente. "
            "La integración se realizará sin modificar los modelos CNN V3."
        )
        note_text.setObjectName("bodyText")
        note_text.setWordWrap(True)
        note_layout.addWidget(note_text)
        root.addWidget(note)
        root.addStretch()
        scroll.setWidget(content)
