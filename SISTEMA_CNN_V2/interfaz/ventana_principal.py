from __future__ import annotations

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QPushButton, QStackedWidget, QFrame
)

from .paginas.inicio import InicioPage
from .paginas.portada_feria import PortadaFeria
from .paginas.reconocimiento import ReconocimientoPage
from .paginas.entrenamiento import EntrenamientoPage
from .paginas.datos import DatosPage
from .paginas.robustez import RobustezPage
from .paginas.camara_hardware import CamaraHardwarePage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CNN EPROM System · V4 Edición Feria")
        self.resize(1440, 920)
        self.setMinimumSize(1080, 720)

        central = QWidget()
        central.setObjectName("appRoot")
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(226)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(17, 22, 17, 18)
        side.setSpacing(8)

        brand = QLabel("CNN")
        brand.setObjectName("brandTitle")
        subbrand = QLabel("EPROM SYSTEM  /  V4")
        subbrand.setObjectName("brandSubtitle")
        side.addWidget(brand)
        side.addWidget(subbrand)
        side.addSpacing(21)

        nav_title = QLabel("EXPLORA EL SISTEMA")
        nav_title.setObjectName("navSection")
        side.addWidget(nav_title)

        self.stack = QStackedWidget()
        self.pages = [
            PortadaFeria(),
            ReconocimientoPage(),
            EntrenamientoPage(),
            DatosPage(),
            RobustezPage(),
            CamaraHardwarePage(),
            InicioPage(),
        ]
        for page in self.pages:
            self.stack.addWidget(page)

        nav_items = [
            ("01", "Inicio"),
            ("02", "Reconocimiento"),
            ("03", "Entrenamiento"),
            ("04", "Datos y trazabilidad"),
            ("05", "Robustez"),
            ("06", "Cámara y hardware"),
            ("07", "Referencia técnica"),
        ]
        self.nav_buttons = []
        for index, (number, label) in enumerate(nav_items):
            button = QPushButton(f"{number}    {label}")
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setMinimumHeight(39)
            button.clicked.connect(lambda checked=False, i=index: self.change_page(i))
            side.addWidget(button)
            self.nav_buttons.append(button)

        side.addStretch()
        divider = QFrame()
        divider.setObjectName("sidebarDivider")
        divider.setFixedHeight(1)
        side.addWidget(divider)
        status = QLabel("3 MODELOS · SOLO LECTURA")
        status.setObjectName("sidebarFooter")
        side.addWidget(status)
        version = QLabel("RECONOCIMIENTO V3 + EMULADORA B3.4")
        version.setObjectName("sidebarVersion")
        side.addWidget(version)

        main_area = QWidget()
        main_area.setObjectName("mainArea")
        main_layout = QVBoxLayout(main_area)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("topbar")
        top_layout = QHBoxLayout(topbar)
        top_layout.setContentsMargins(25, 11, 25, 11)
        title_block = QVBoxLayout()
        title_block.setSpacing(2)
        app_title = QLabel("Sistema de reconocimiento inteligente")
        app_title.setObjectName("topbarTitle")
        app_subtitle = QLabel("Clasificación de patrones binarios almacenados en memoria EPROM")
        app_subtitle.setObjectName("topbarSubtitle")
        title_block.addWidget(app_title)
        title_block.addWidget(app_subtitle)
        top_layout.addLayout(title_block)
        top_layout.addStretch()
        badge = QLabel("●  3 MODELOS · SOLO INFERENCIA")
        badge.setObjectName("topbarBadge")
        top_layout.addWidget(badge)
        full = QPushButton("Pantalla completa")
        full.setStyleSheet("background:#1769AA;color:white;padding:9px;border-radius:7px;")
        full.clicked.connect(lambda: self.showNormal() if self.isFullScreen() else self.showFullScreen())
        top_layout.addWidget(full)
        main_layout.addWidget(topbar)
        main_layout.addWidget(self.stack, 1)

        root.addWidget(sidebar)
        root.addWidget(main_area, 1)
        self.pages[0].navegar.connect(self.change_page)
        self.pages[0].tecnico.connect(lambda: self.change_page(6))
        self.change_page(0)

    def change_page(self, index: int):
        self.stack.setCurrentIndex(index)
        for i, button in enumerate(self.nav_buttons):
            button.setChecked(i == index)
