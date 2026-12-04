from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel, QFrame

from .componentes import make_card, page_heading


class EmulacionPage(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(18)
        root.addLayout(page_heading(
            "Emulación del comparador",
            "Módulo reservado para la tercera CNN, cuyo objetivo será aprender la dirección de memoria seleccionada por el comparador."
        ))
        card = make_card(object_name="heroCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(30, 30, 30, 30)
        title = QLabel("TERCERA CNN · EN DESARROLLO")
        title.setObjectName("heroTitle")
        description = QLabel(
            "Este módulo se habilitará en la Fase 3, después de validar el simulador "
            "del hardware y generar el dataset específico de emulación. "
            "Las dos CNN de reconocimiento actuales permanecerán independientes."
        )
        description.setObjectName("heroDescription")
        description.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(description)
        root.addWidget(card)
        root.addStretch()
