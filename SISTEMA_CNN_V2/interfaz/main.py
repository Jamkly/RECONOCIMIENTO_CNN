from __future__ import annotations

import sys
from pathlib import Path

# Permite ejecutar este archivo directamente desde la raíz del proyecto.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication

from interfaz.ventana_principal import MainWindow


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("CNN EPROM System V3")

    style_path = Path(__file__).resolve().parent / "estilos" / "tema.qss"
    if style_path.exists():
        app.setStyleSheet(style_path.read_text(encoding="utf-8"))

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
