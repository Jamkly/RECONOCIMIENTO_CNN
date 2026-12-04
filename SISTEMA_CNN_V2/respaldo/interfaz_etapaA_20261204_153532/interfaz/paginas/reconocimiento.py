from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QGridLayout, QFrame, QProgressBar, QTableWidget, QTableWidgetItem,
    QMessageBox
)

from ..servicios.datos import ProjectData
from ..servicios.modelos import ModelRuntime
from .componentes import make_card, page_heading, section_title, configure_table


class InferenceWorker(QThread):
    completed = Signal(dict)
    failed = Signal(str)
    status = Signal(str)

    def __init__(self, matrix):
        super().__init__()
        self.matrix = np.asarray(matrix, dtype=np.float32)

    def run(self):
        try:
            self.status.emit("Cargando modelos y calculando predicciones…")
            result = ModelRuntime.predict_both(self.matrix)
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class MatrixEditor(QWidget):
    def __init__(self, editable=True):
        super().__init__()
        self.editable = editable
        self.buttons = []
        grid = QGridLayout(self)
        grid.setSpacing(5)
        grid.setContentsMargins(0, 0, 0, 0)
        for r in range(8):
            row = []
            for c in range(8):
                button = QPushButton("0")
                button.setCheckable(True)
                button.setFixedSize(39, 39)
                button.setObjectName("pixelButton")
                button.setChecked(False)
                button.setEnabled(editable)
                button.toggled.connect(
                    lambda checked, b=button: b.setText("1" if checked else "0")
                )
                grid.addWidget(button, r, c)
                row.append(button)
            self.buttons.append(row)

    def matrix(self):
        return np.asarray(
            [[1 if button.isChecked() else 0 for button in row]
             for row in self.buttons],
            dtype=np.float32
        )

    def set_matrix(self, matrix):
        array = np.asarray(matrix).reshape(8, 8)
        for r in range(8):
            for c in range(8):
                self.buttons[r][c].setChecked(bool(array[r, c]))

    def clear(self):
        self.set_matrix(np.zeros((8, 8), dtype=np.uint8))


class ModelResultCard(QFrame):
    def __init__(self, title, accent):
        super().__init__()
        self.setObjectName("resultCard")
        self.accent = accent
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 17, 18, 17)
        layout.setSpacing(10)

        top = QHBoxLayout()
        self.title = QLabel(title)
        self.title.setObjectName("resultModelTitle")
        self.state = QLabel("SIN EJECUTAR")
        self.state.setObjectName("smallPill")
        top.addWidget(self.title)
        top.addStretch()
        top.addWidget(self.state)
        layout.addLayout(top)

        self.character = QLabel("—")
        self.character.setObjectName("resultCharacter")
        self.address = QLabel("Dirección EPROM: —")
        self.address.setObjectName("resultAddress")
        self.confidence = QProgressBar()
        self.confidence.setRange(0, 10000)
        self.confidence.setValue(0)
        self.confidence.setFormat("Confianza: —")
        self.confidence.setFixedHeight(20)
        self.confidence.setStyleSheet(
            "QProgressBar { background:#E9EEF5; border:0; border-radius:9px; "
            "color:#253449; text-align:center; font-size:10px; }"
            f"QProgressBar::chunk {{ background:{accent}; border-radius:9px; }}"
        )
        layout.addWidget(self.character)
        layout.addWidget(self.address)
        layout.addWidget(self.confidence)

        self.table = QTableWidget(3, 3)
        self.table.setHorizontalHeaderLabels(["TOP", "CARÁCTER", "CONFIANZA"])
        self.table.verticalHeader().setVisible(False)
        self.table.setFixedHeight(142)
        configure_table(self.table)
        layout.addWidget(self.table)

    def set_result(self, rows):
        if not rows:
            return
        best = rows[0]
        self.character.setText(best["character"])
        self.address.setText(
            f"Dirección EPROM: {best['address']}  ·  0x{best['address']:03X}"
        )
        percent = best["probability"] * 100
        self.confidence.setValue(int(percent * 100))
        self.confidence.setFormat(f"Confianza principal: {percent:.4f}%")
        self.state.setText("PREDICCIÓN LISTA")
        for index, item in enumerate(rows):
            values = [
                str(index + 1),
                item["character"],
                f"{item['probability'] * 100:.4f}%"
            ]
            for col, value in enumerate(values):
                cell = QTableWidgetItem(value)
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(index, col, cell)


class ReconocimientoPage(QWidget):
    def __init__(self):
        super().__init__()
        self.data = ProjectData()
        self.worker = None
        self.patterns = self.data.classes

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(18)
        root.addLayout(page_heading(
            "Reconocimiento de caracteres",
            "Introduce una matriz binaria de 8 × 8 y ejecuta las dos CNN sobre exactamente la misma entrada."
        ))

        content = QHBoxLayout()
        content.setSpacing(16)

        editor_card = make_card(object_name="panelCard")
        editor_layout = QVBoxLayout(editor_card)
        editor_layout.setContentsMargins(18, 18, 18, 18)
        editor_layout.setSpacing(12)
        editor_layout.addWidget(section_title("Matriz de entrada"))

        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Cargar patrón EPROM:"))
        self.sample_selector = QComboBox()
        for item in self.patterns:
            self.sample_selector.addItem(
                f"{item['caracter']}  ·  clase {item['etiqueta']}",
                item
            )
        self.sample_selector.currentIndexChanged.connect(self.load_selected_pattern)
        selector_row.addWidget(self.sample_selector, 1)
        editor_layout.addLayout(selector_row)

        self.editor = MatrixEditor(editable=True)
        editor_layout.addWidget(self.editor, alignment=Qt.AlignmentFlag.AlignCenter)

        controls = QHBoxLayout()
        self.clear_button = QPushButton("Limpiar")
        self.clear_button.setObjectName("secondaryButton")
        self.clear_button.clicked.connect(self.editor.clear)
        self.invert_button = QPushButton("Invertir")
        self.invert_button.setObjectName("secondaryButton")
        self.invert_button.clicked.connect(self.invert_matrix)
        self.run_button = QPushButton("Ejecutar ambas CNN")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self.run_inference)
        controls.addWidget(self.clear_button)
        controls.addWidget(self.invert_button)
        editor_layout.addLayout(controls)
        editor_layout.addWidget(self.run_button)

        self.status_label = QLabel(
            "Selecciona un patrón original o modifica los píxeles para probar una matriz."
        )
        self.status_label.setObjectName("hintLabel")
        self.status_label.setWordWrap(True)
        editor_layout.addWidget(self.status_label)
        content.addWidget(editor_card, 1)

        results_panel = QWidget()
        results_layout = QVBoxLayout(results_panel)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(12)
        results_layout.addWidget(section_title("Resultados comparativos"))

        self.compact_card = ModelResultCard("CNN COMPACTA", "#3B82F6")
        self.deep_card = ModelResultCard("CNN PROFUNDA", "#0D9488")
        results_layout.addWidget(self.compact_card)
        results_layout.addWidget(self.deep_card)

        self.comparison = make_card(object_name="comparisonCard")
        comparison_layout = QVBoxLayout(self.comparison)
        comparison_layout.setContentsMargins(16, 13, 16, 13)
        self.comparison_title = QLabel("Comparación pendiente")
        self.comparison_title.setObjectName("comparisonTitle")
        self.comparison_detail = QLabel(
            "Las dos predicciones aparecerán aquí después de ejecutar el reconocimiento."
        )
        self.comparison_detail.setObjectName("hintLabel")
        self.comparison_detail.setWordWrap(True)
        comparison_layout.addWidget(self.comparison_title)
        comparison_layout.addWidget(self.comparison_detail)
        results_layout.addWidget(self.comparison)
        results_layout.addStretch()
        content.addWidget(results_panel, 1)
        root.addLayout(content, 1)

        if self.patterns:
            default_index = next(
                (i for i, item in enumerate(self.patterns)
                 if item.get("caracter") == "A"),
                0
            )
            self.sample_selector.setCurrentIndex(default_index)
            self.load_selected_pattern(default_index)

    def load_selected_pattern(self, index):
        if index < 0 or index >= len(self.patterns):
            return
        item = self.patterns[index]
        self.editor.set_matrix(item["matriz"])
        self.status_label.setText(
            f"Patrón original: {item['caracter']} · clase {item['etiqueta']} · "
            f"dirección EPROM 0x{int(item['direccion_real']):03X}. "
            "Puedes modificar sus píxeles antes de reconocer."
        )

    def invert_matrix(self):
        matrix = 1 - self.editor.matrix()
        self.editor.set_matrix(matrix)

    def run_inference(self):
        matrix = self.editor.matrix()
        if matrix.shape != (8, 8):
            QMessageBox.warning(self, "Matriz inválida", "La entrada debe ser de 8 × 8.")
            return

        self.run_button.setEnabled(False)
        self.status_label.setText("Preparando inferencia. La primera ejecución puede tardar más por la carga de TensorFlow.")
        self.worker = InferenceWorker(matrix)
        self.worker.status.connect(self.status_label.setText)
        self.worker.completed.connect(self.show_results)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(lambda: self.run_button.setEnabled(True))
        self.worker.start()

    def show_results(self, results):
        self.compact_card.set_result(results["COMPACTA"])
        self.deep_card.set_result(results["PROFUNDA"])
        compact = results["COMPACTA"][0]
        deep = results["PROFUNDA"][0]

        if results["coinciden"]:
            self.comparison_title.setText("Las dos CNN coinciden")
            self.comparison_title.setStyleSheet("color:#15803D; font-weight:800;")
            self.comparison_detail.setText(
                f"Ambas predicen «{compact['character']}» y asignan la dirección "
                f"EPROM {compact['address']} (0x{compact['address']:03X})."
            )
        else:
            self.comparison_title.setText("Las predicciones no coinciden")
            self.comparison_title.setStyleSheet("color:#B45309; font-weight:800;")
            self.comparison_detail.setText(
                f"Compacta: «{compact['character']}» · Profunda: «{deep['character']}». "
                "Conviene revisar la matriz y considerar las alternativas TOP 3."
            )
        self.status_label.setText("Inferencia completada. Los modelos no fueron modificados.")

    def show_error(self, message):
        self.status_label.setText("No se pudo completar la inferencia.")
        QMessageBox.critical(
            self, "Error al ejecutar las CNN",
            f"{message}\n\nVerifica que los dos modelos estén en modelos\\v3."
        )
