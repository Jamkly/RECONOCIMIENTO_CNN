from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt, QEvent, QThread, Signal
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QGridLayout, QFrame, QProgressBar, QTableWidget, QTableWidgetItem,
    QMessageBox, QScrollArea, QSizePolicy
)

from ..servicios.datos import ProjectData
from ..servicios.modelos import ModelRuntime
from .componentes import make_card, page_heading, section_title, configure_table


from .resultados_feria import ExhibitionCard


class InferenceWorker(QThread):
    completed = Signal(dict)
    failed = Signal(str)
    status = Signal(str)

    def __init__(self, matrix):
        super().__init__()
        self.matrix = np.asarray(matrix, dtype=np.float32)

    def run(self):
        try:
            self.status.emit("Cargando las tres CNN en modo de inferencia y calculando predicciones…")
            result = ModelRuntime.predict_all(self.matrix)
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class MatrixEditor(QWidget):
    """Editor 8x8: clic/arrastre izquierdo pinta 1; derecho borra a 0."""

    changed = Signal()

    def __init__(self, editable=True):
        super().__init__()
        self.editable = editable
        self.buttons = []
        self._button_positions = {}
        self._paint_value: int | None = None
        grid = QGridLayout(self)
        grid.setSpacing(5)
        grid.setContentsMargins(0, 0, 0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        for r in range(8):
            row = []
            for c in range(8):
                button = QPushButton("0")
                button.setCheckable(True)
                button.setFixedSize(36, 36)
                button.setStyleSheet("QPushButton {background:#1C3048;color:#A5B8D0;border:1px solid #36516D;border-radius:7px;font-weight:700;} QPushButton:checked {background:#38BDF8;color:#091323;border:1px solid #7DD3FC;}")
                button.setObjectName("pixelButton")
                button.setChecked(False)
                button.toggled.connect(lambda _: self.changed.emit())
                button.setEnabled(editable)
                button.setMouseTracking(True)
                button.setToolTip(
                    f"Fila {r + 1}, columna {c + 1}\n"
                    "Clic/arrastre izquierdo: marcar 1\n"
                    "Clic/arrastre derecho: borrar a 0"
                )
                button.installEventFilter(self)
                self._button_positions[button] = (r, c)
                grid.addWidget(button, r, c)
                row.append(button)
            self.buttons.append(row)

    def eventFilter(self, watched, event):
        if watched not in self._button_positions or not self.editable:
            return super().eventFilter(watched, event)

        event_type = event.type()
        if event_type == QEvent.Type.MouseButtonPress:
            if event.button() == Qt.MouseButton.LeftButton:
                self._paint_value = 1
            elif event.button() == Qt.MouseButton.RightButton:
                self._paint_value = 0
            else:
                return True
            self._set_button(watched, self._paint_value)
            return True

        if event_type == QEvent.Type.MouseMove and self._paint_value is not None:
            # El movimiento se entrega al botón que inició el arrastre; usamos
            # coordenadas globales para localizar la casilla que está debajo del cursor.
            target_pos = self.mapFromGlobal(event.globalPosition().toPoint())
            target = self.childAt(target_pos)
            if target in self._button_positions:
                self._set_button(target, self._paint_value)
            return True

        if event_type == QEvent.Type.MouseButtonRelease:
            self._paint_value = None
            return True

        return super().eventFilter(watched, event)

    @staticmethod
    def _set_button(button, value):
        button.setChecked(bool(value))
        button.setText("1" if value else "0")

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
                self._set_button(self.buttons[r][c], int(array[r, c]))

    def clear(self):
        self.set_matrix(np.zeros((8, 8), dtype=np.uint8))


class ModelResultCard(ExhibitionCard):
    pass


class PendingResultCard(QFrame):
    def __init__(self, title, status, description, object_name="pendingCard"):
        super().__init__()
        self.setObjectName(object_name)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(6)
        top = QHBoxLayout()
        title_label = QLabel(title)
        title_label.setObjectName("resultModelTitle")
        state = QLabel(status)
        state.setObjectName("smallPill")
        top.addWidget(title_label)
        top.addStretch()
        top.addWidget(state)
        state.setStyleSheet("background:#263C57;color:#FBBF24;border-radius:6px;padding:6px;font-size:11px;")
        state.setFixedHeight(28)
        layout.addLayout(top)
        flow = QLabel("8 bytes  →  RAM  →  Comparador  →  6 bits")
        flow.setWordWrap(True)
        flow.setAlignment(Qt.AlignmentFlag.AlignCenter)
        flow.setStyleSheet("color:#FBBF24;font-size:17px;font-weight:700;padding:12px;")
        layout.addWidget(flow)
        description_label = QLabel(description)
        description_label.setObjectName("bodyText")
        description_label.setWordWrap(True)
        layout.addWidget(description_label)
        layout.addStretch()


class ReconocimientoPage(QWidget):
    def __init__(self):
        super().__init__()
        self.setStyleSheet("""
            QWidget#recognitionV4 {background:#091323;}
            QFrame#panelCard, QFrame#comparisonCard, QFrame#pendingCard {background:#13243B;border:1px solid #36516D;border-radius:12px;}
            QLabel#pageTitle, QLabel#sectionTitle, QLabel#comparisonTitle, QLabel#resultModelTitle {color:#F8FAFC;}
            QLabel#pageSubtitle, QLabel#hintLabel, QLabel#bodyText {color:#B6C9DF;}
            QPushButton#primaryButton {background:#1769AA;color:white;border-radius:8px;padding:12px;font-weight:700;}
            QPushButton#secondaryButton {background:#263C57;color:#E5EEF9;border-radius:8px;padding:8px;}
            QPushButton#primaryButton:disabled {background:#334155;color:#94A3B8;}
        """)
        self.data = ProjectData()
        self.worker = None
        self.patterns = self.data.classes

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        content_widget = QWidget()
        content_widget.setObjectName("recognitionV4")
        root = QVBoxLayout(content_widget)
        root.setContentsMargins(28, 16, 28, 20)
        root.setSpacing(16)
        root.addLayout(page_heading(
            "Laboratorio de inteligencia artificial",
            "Dibuja una letra o un número. Descubre cómo interpretan tu dibujo tres redes neuronales."
        ))

        content = QHBoxLayout()
        content.setSpacing(15)

        editor_card = make_card(object_name="panelCard")
        editor_layout = QVBoxLayout(editor_card)
        editor_layout.setContentsMargins(17, 16, 17, 16)
        editor_layout.setSpacing(7)
        editor_layout.addWidget(section_title("Matriz de entrada"))

        selector_row = QHBoxLayout()
        selector_label = QLabel("Patrón original:")
        selector_label.setStyleSheet("color:#B6C9DF;")
        selector_row.addWidget(selector_label)
        self.sample_selector = QComboBox()
        for item in self.patterns:
            self.sample_selector.addItem(
                f"{item['caracter']}  ·  clase {item['etiqueta']}", item
            )
        self.sample_selector.currentIndexChanged.connect(self.load_selected_pattern)
        selector_row.addWidget(self.sample_selector, 1)
        editor_layout.addLayout(selector_row)

        self.editor = MatrixEditor(editable=True)
        editor_layout.addWidget(self.editor, alignment=Qt.AlignmentFlag.AlignCenter)

        help_label = QLabel(
            "Dibujar: mantén presionado el clic izquierdo y arrastra. "
            "Borrar: mantén presionado el clic derecho y arrastra."
        )
        help_label.setObjectName("hintLabel")
        help_label.setWordWrap(True)
        editor_layout.addWidget(help_label)
        self.bits_label = QLabel()
        self.bits_label.setWordWrap(True)
        self.bits_label.setStyleSheet("color:#7DD3FC;font-weight:700;padding:8px;")
        editor_layout.addWidget(self.bits_label)
        self.editor.changed.connect(self.actualizar_bits)

        controls = QHBoxLayout()
        self.clear_button = QPushButton("Limpiar")
        self.clear_button.setObjectName("secondaryButton")
        self.clear_button.clicked.connect(self.editor.clear)
        controls.addWidget(self.clear_button)
        editor_layout.addLayout(controls)
        ruido = QPushButton("Desafío: alterar 5 bits")
        ruido.setObjectName("secondaryButton")
        ruido.clicked.connect(self.alterar)
        editor_layout.addWidget(ruido)
        self.ruido_button = ruido

        self.run_button = QPushButton("Ejecutar las tres CNN")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self.run_inference)
        editor_layout.addWidget(self.run_button)

        self.status_label = QLabel(
            "Selecciona un patrón original o dibuja una matriz nueva."
        )
        self.status_label.setObjectName("hintLabel")
        self.status_label.setWordWrap(True)
        editor_layout.addWidget(self.status_label)
        content.addWidget(editor_card, 1, Qt.AlignmentFlag.AlignTop)

        results_panel = QWidget()
        results_layout = QVBoxLayout(results_panel)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(10)
        results_layout.addWidget(section_title("Resultados comparativos"))

        self.compact_card = ModelResultCard("CNN COMPACTA · V3", "#3B82F6")
        self.deep_card = ModelResultCard("CNN PROFUNDA · V3", "#0D9488")
        cards = QGridLayout()
        cards.addWidget(self.compact_card, 0, 0)
        cards.addWidget(self.deep_card, 0, 1)

        self.emulator_card = ModelResultCard("CNN EMULADORA · B3.4", "#8B5CF6")
        cards.addWidget(self.emulator_card, 1, 0)

        self.hardware_card = PendingResultCard(
            "COMPARADOR FÍSICO · ARDUINO",
            "SIN LECTURA",
            "El circuito recibe la matriz y devuelve un código de 6 bits. Para obtener una respuesta real, abre Cámara y hardware."
        )
        cards.addWidget(self.hardware_card, 1, 1)
        results_layout.addLayout(cards)

        self.comparison = make_card(object_name="comparisonCard")
        comparison_layout = QVBoxLayout(self.comparison)
        comparison_layout.setContentsMargins(15, 12, 15, 12)
        self.comparison_title = QLabel("Comparación pendiente")
        self.comparison_title.setObjectName("comparisonTitle")
        self.comparison_detail = QLabel(
            "Las tres predicciones aparecerán aquí después de ejecutar el reconocimiento."
        )
        self.comparison_detail.setObjectName("hintLabel")
        self.comparison_detail.setWordWrap(True)
        comparison_layout.addWidget(self.comparison_title)
        comparison_layout.addWidget(self.comparison_detail)
        results_layout.addWidget(self.comparison)
        results_layout.addStretch()
        content.addWidget(results_panel, 2)
        root.addLayout(content)
        root.addStretch()

        if self.patterns:
            default_index = next(
                (i for i, item in enumerate(self.patterns) if item.get("caracter") == "A"),
                0
            )
            self.sample_selector.setCurrentIndex(default_index)
            self.load_selected_pattern(default_index)
        scroll.setWidget(content_widget)
        self.actualizar_bits()

    def actualizar_bits(self):
        matriz = self.editor.matrix().astype(int)
        datos = [sum(int(b) << (7-i) for i,b in enumerate(row)) for row in matriz]
        self.bits_label.setText(f"{int(matriz.sum())} / 64 bits activos · 8 bytes\nHEX: " + " ".join(f"{b:02X}" for b in datos))
        if hasattr(self, "compact_card"):
            for card in (self.compact_card,self.deep_card,self.emulator_card):
                card.clear()
            self.comparison_title.setText("Entrada modificada · ejecuta las CNN")
            self.comparison_title.setStyleSheet("color:#7DD3FC;font-weight:800;")
            self.comparison_detail.setText("Los resultados anteriores ya no corresponden a esta matriz.")

    def alterar(self):
        matriz = self.editor.matrix().copy().reshape(-1)
        indices = np.random.default_rng().choice(64,5,replace=False)
        matriz[indices] = 1 - matriz[indices]
        self.editor.set_matrix(matriz.reshape(8,8))
        self.status_label.setText("Se alteraron cinco bits distintos de la entrada.")

    def load_selected_pattern(self, index):
        if index < 0 or index >= len(self.patterns):
            return
        item = self.patterns[index]
        self.editor.set_matrix(item["matriz"])
        self.status_label.setText(
            f"Patrón original: {item['caracter']} · clase {item['etiqueta']} · "
            f"dirección EPROM 0x{int(item['direccion_real']):03X}. "
            "Puedes modificarlo con clic y arrastre antes de reconocer."
        )

    def invert_matrix(self):
        self.editor.set_matrix(1 - self.editor.matrix())

    def run_inference(self):
        matrix = self.editor.matrix()
        if matrix.shape != (8, 8) or not np.isin(matrix, [0, 1]).all():
            QMessageBox.warning(self, "Matriz inválida", "La entrada debe ser una matriz binaria de 8×8.")
            return

        self.run_button.setEnabled(False)
        for widget in (self.editor,self.sample_selector,self.clear_button,self.ruido_button):
            widget.setEnabled(False)
        for card in (self.compact_card,self.deep_card,self.emulator_card):
            card.clear("PROCESANDO")
        self.status_label.setText(
            "Preparando inferencia. La primera ejecución puede tardar más por la carga de TensorFlow."
        )
        self.worker = InferenceWorker(matrix)
        self.worker.status.connect(self.status_label.setText)
        self.worker.completed.connect(self.show_results)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.finalizar)
        self.worker.start()

    def finalizar(self):
        for widget in (self.editor,self.sample_selector,self.clear_button,self.ruido_button,self.run_button):
            widget.setEnabled(True)

    def show_results(self, results):
        self.compact_card.set_result(results["COMPACTA"])
        self.deep_card.set_result(results["PROFUNDA"])
        self.emulator_card.set_result(results["EMULADORA"])
        compact = results["COMPACTA"][0]
        deep = results["PROFUNDA"][0]
        emulator = results["EMULADORA"][0]

        predictions = {
            "compacta": compact,
            "profunda": deep,
            "emuladora": emulator,
        }
        grouped = {}
        for model_name, item in predictions.items():
            grouped.setdefault(item["class_id"], []).append(model_name)

        if results["coinciden_todas"]:
            self.comparison_title.setText("Coincidencia unánime de las tres CNN")
            self.comparison_title.setStyleSheet("color:#34D399; font-weight:800;")
            self.comparison_detail.setText(
                f"Las tres redes predicen «{compact['character']}» y la dirección "
                f"EPROM {compact['address']} (0x{compact['address']:03X})."
            )
        else:
            consensus = max(grouped.values(), key=len)
            consensus_names = " y ".join(consensus)
            self.comparison_title.setText("Comparación de las tres predicciones")
            self.comparison_title.setStyleSheet("color:#FBBF24; font-weight:800;")
            detail = (
                f"Compacta: «{compact['character']}» · dirección 0x{compact['address']:03X}.\n"
                f"Profunda: «{deep['character']}» · dirección 0x{deep['address']:03X}.\n"
                f"Emuladora: «{emulator['character']}» · dirección 0x{emulator['address']:03X}."
            )
            if len(consensus) == 2:
                detail += f"\nCoincidencia parcial: {consensus_names}."
            else:
                detail += "\nLas tres redes entregaron clases diferentes."
            self.comparison_detail.setText(detail)
        self.status_label.setText(
            "Inferencia completada. Las tres redes se utilizaron en modo de solo lectura; "
            "no se modificaron ni reentrenaron sus pesos."
        )

    def show_error(self, message):
        for card in (self.compact_card,self.deep_card,self.emulator_card):
            card.clear("ERROR")
        self.status_label.setText("No se pudo completar la inferencia.")
        QMessageBox.critical(
            self, "Error al ejecutar las CNN",
            f"{message}\n\nVerifica los modelos V3 en modelos\\v3 y la CNN emuladora "
            "en modelos\\emuladora\\piloto_v1\\sin_pesos."
        )
