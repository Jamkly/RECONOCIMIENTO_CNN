from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QComboBox, QTableWidget, QFrame, QTabWidget, QSpinBox,
    QScrollArea
)

from ..servicios.datos import ProjectData
from .componentes import make_card, metric_card, page_heading, section_title, fill_table


class PatternPreview(QWidget):
    def __init__(self, cell_size=23):
        super().__init__()
        layout = QGridLayout(self)
        layout.setSpacing(4)
        layout.setContentsMargins(0, 0, 0, 0)
        self.cells = []
        for r in range(8):
            row = []
            for c in range(8):
                cell = QLabel("0")
                cell.setFixedSize(cell_size, cell_size)
                cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cell.setObjectName("previewPixel")
                layout.addWidget(cell, r, c)
                row.append(cell)
            self.cells.append(row)

    def set_matrix(self, matrix):
        array = np.asarray(matrix).reshape(8, 8)
        for r in range(8):
            for c in range(8):
                value = int(array[r, c])
                cell = self.cells[r][c]
                cell.setText(str(value))
                cell.setProperty("on", value == 1)
                cell.style().unpolish(cell)
                cell.style().polish(cell)


class DatasetExplorer(QWidget):
    def __init__(self, data: ProjectData):
        super().__init__()
        self.data = data
        self.dataset = data.load_dataset()
        self.current_indices = np.asarray([], dtype=np.int64)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 16)
        root.setSpacing(12)

        if self.dataset is None:
            unavailable = make_card(object_name="warningCard")
            unavailable_layout = QVBoxLayout(unavailable)
            unavailable_layout.setContentsMargins(16, 14, 16, 14)
            unavailable_layout.addWidget(section_title("Dataset V3 no disponible"))
            message = QLabel(
                "No se encontró o no se pudo leer dataset_reconocimiento_v3.npz. "
                "El explorador no inventará muestras: coloca el archivo original en "
                "datos\\reconocimiento\\v3 para habilitar esta consulta."
            )
            message.setObjectName("bodyText")
            message.setWordWrap(True)
            unavailable_layout.addWidget(message)
            root.addWidget(unavailable)
            root.addStretch()
            return

        intro = QLabel(
            "Este es el dataset compartido por CNN compacta y CNN profunda. "
            "Puedes consultar matrices reales del archivo NPZ; el explorador no modifica sus datos."
        )
        intro.setObjectName("bodyText")
        intro.setWordWrap(True)
        root.addWidget(intro)

        controls_card = make_card(object_name="panelCard")
        controls = QGridLayout(controls_card)
        controls.setContentsMargins(14, 12, 14, 12)
        controls.setHorizontalSpacing(12)
        controls.setVerticalSpacing(7)

        controls.addWidget(QLabel("Conjunto"), 0, 0)
        self.split_selector = QComboBox()
        self.split_selector.addItem("Entrenamiento", "train")
        self.split_selector.addItem("Validación", "val")
        self.split_selector.addItem("Prueba", "test")
        controls.addWidget(self.split_selector, 1, 0)

        controls.addWidget(QLabel("Carácter / clase"), 0, 1)
        self.class_selector = QComboBox()
        for item in self.data.classes:
            self.class_selector.addItem(
                f"{item['caracter']} · clase {item['etiqueta']}", int(item["etiqueta"])
            )
        controls.addWidget(self.class_selector, 1, 1)

        controls.addWidget(QLabel("Muestra de esa clase"), 0, 2)
        self.sample_selector = QSpinBox()
        self.sample_selector.setMinimum(1)
        self.sample_selector.setMaximum(1)
        controls.addWidget(self.sample_selector, 1, 2)

        self.count_label = QLabel("0 muestras disponibles")
        self.count_label.setObjectName("hintLabel")
        controls.addWidget(self.count_label, 1, 3)
        root.addWidget(controls_card)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(14)
        matrix_card = make_card(object_name="panelCard")
        matrix_layout = QVBoxLayout(matrix_card)
        matrix_layout.setContentsMargins(15, 13, 15, 13)
        matrix_layout.addWidget(section_title("Matriz binaria 8×8"))
        self.preview = PatternPreview(cell_size=25)
        matrix_layout.addWidget(self.preview, alignment=Qt.AlignmentFlag.AlignCenter)
        self.sample_info = QLabel("Selecciona una muestra.")
        self.sample_info.setObjectName("bodyText")
        self.sample_info.setWordWrap(True)
        matrix_layout.addWidget(self.sample_info)
        preview_row.addWidget(matrix_card, 1)

        binary_card = make_card(object_name="noteCard")
        binary_layout = QVBoxLayout(binary_card)
        binary_layout.setContentsMargins(15, 13, 15, 13)
        binary_layout.addWidget(section_title("Representación de la muestra"))
        binary_layout.addWidget(QLabel("Filas binarias · MSB primero"))
        self.binary_rows = QLabel("—")
        self.binary_rows.setObjectName("binaryData")
        self.binary_rows.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        binary_layout.addWidget(self.binary_rows)
        binary_layout.addSpacing(7)
        binary_layout.addWidget(QLabel("Bytes por fila · hexadecimal"))
        self.hex_bytes = QLabel("—")
        self.hex_bytes.setObjectName("binaryData")
        self.hex_bytes.setWordWrap(True)
        self.hex_bytes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        binary_layout.addWidget(self.hex_bytes)
        binary_layout.addStretch()
        preview_row.addWidget(binary_card, 1)
        root.addLayout(preview_row)

        self.split_selector.currentIndexChanged.connect(self.refresh_samples)
        self.class_selector.currentIndexChanged.connect(self.refresh_samples)
        self.sample_selector.valueChanged.connect(self.show_sample)
        self.refresh_samples()

    def refresh_samples(self, *_):
        split = self.split_selector.currentData()
        x = self.dataset[f"X_{split}"]
        y = self.dataset[f"y_{split}"]
        class_id = int(self.class_selector.currentData())
        self.current_indices = np.flatnonzero(y == class_id)
        count = int(len(self.current_indices))
        self.sample_selector.blockSignals(True)
        self.sample_selector.setRange(1, max(1, count))
        self.sample_selector.setValue(1)
        self.sample_selector.setEnabled(count > 0)
        self.sample_selector.blockSignals(False)
        self.count_label.setText(f"{count} muestras de esta clase en el conjunto")
        self.show_sample()

    def show_sample(self, *_):
        if len(self.current_indices) == 0:
            self.sample_info.setText("No hay muestras de esta clase en el conjunto seleccionado.")
            self.binary_rows.setText("—")
            self.hex_bytes.setText("—")
            self.preview.set_matrix(np.zeros((8, 8), dtype=np.uint8))
            return

        split = self.split_selector.currentData()
        x = self.dataset[f"X_{split}"]
        y = self.dataset[f"y_{split}"]
        local_position = min(self.sample_selector.value() - 1, len(self.current_indices) - 1)
        dataset_index = int(self.current_indices[local_position])
        matrix = np.asarray(x[dataset_index]).reshape(8, 8).astype(np.uint8)
        class_id = int(y[dataset_index])
        character = self.data.class_name(class_id)
        address = self.data.address(class_id)

        self.preview.set_matrix(matrix)
        self.sample_info.setText(
            f"Conjunto: {split.upper()} · Índice en NPZ: {dataset_index} · "
            f"Muestra {local_position + 1} de {len(self.current_indices)} · "
            f"Carácter: {character} · Clase: {class_id} · Dirección: {address} (0x{address:03X})"
        )
        binary_lines = ["".join(str(int(bit)) for bit in row) for row in matrix]
        hex_lines = [f"{int(bits, 2):02X}" for bits in binary_lines]
        self.binary_rows.setText("\n".join(binary_lines))
        self.hex_bytes.setText("   ".join(hex_lines))


class DatosPage(QWidget):
    def __init__(self):
        super().__init__()
        self.data = ProjectData()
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
            "Datos y trazabilidad",
            "Consulta la procedencia, generación, distribución y muestras reales de los datos usados por las CNN de reconocimiento."
        ))

        meta = self.data.metadata
        total = int(meta.get("total_muestras_unicas", 0))
        train = int(meta.get("muestras_entrenamiento", 0))
        val = int(meta.get("muestras_validacion", 0))
        test = int(meta.get("muestras_prueba", 0))
        cards = QGridLayout()
        cards.setSpacing(11)
        cards.addWidget(metric_card(
            "Matrices únicas", f"{total:,}", "Dataset compartido por las dos CNN", "blue"
        ), 0, 0)
        cards.addWidget(metric_card(
            "Entrenamiento", f"{train:,}", f"{train/total*100:.2f}% real del total" if total else "—", "blue"
        ), 0, 1)
        cards.addWidget(metric_card(
            "Validación", f"{val:,}", f"{val/total*100:.2f}% real del total" if total else "—", "cyan"
        ), 0, 2)
        cards.addWidget(metric_card(
            "Prueba", f"{test:,}", f"{test/total*100:.2f}% real del total" if total else "—", "green"
        ), 0, 3)
        root.addLayout(cards)

        tabs = QTabWidget()
        tabs.setObjectName("dataTabs")
        tabs.addTab(self._build_provenance_tab(meta), "Procedencia y distribución")
        tabs.addTab(DatasetExplorer(self.data), "Explorador de muestras")
        tabs.addTab(self._build_emulator_tab(), "Dataset emuladora")
        root.addWidget(tabs)
        root.addStretch()
        scroll.setWidget(content)

    def _build_provenance_tab(self, meta):
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(14, 14, 14, 16)
        root.setSpacing(13)

        source_card = make_card(object_name="noteCard")
        source_layout = QVBoxLayout(source_card)
        source_layout.setContentsMargins(16, 13, 16, 13)
        source_layout.addWidget(section_title("Procedencia y método"))
        source_line = QLabel(
            f"Origen registrado: {meta.get('origen', 'No especificado')} · "
            f"Dimensión: {meta.get('dimension', [8, 8])} · "
            f"Orden de bits: {meta.get('orden_bits', 'No especificado')} · "
            f"Versión: {meta.get('version', '—')}"
        )
        source_line.setObjectName("bodyText")
        source_line.setWordWrap(True)
        method = QLabel(meta.get("metodo", "Método no registrado."))
        method.setObjectName("bodyText")
        method.setWordWrap(True)
        source_layout.addWidget(source_line)
        source_layout.addWidget(method)
        root.addWidget(source_card)

        transform = meta.get("transformaciones", {})
        transform_card = make_card(object_name="panelCard")
        transform_layout = QVBoxLayout(transform_card)
        transform_layout.setContentsMargins(15, 12, 15, 12)
        transform_layout.addWidget(section_title("Criterios de generación registrados"))
        transform_items = [
            ("Desplazamiento máximo", f"{transform.get('desplazamiento_maximo', '—')} casillas"),
            ("Desplazamientos sin recorte", str(transform.get("desplazamiento_sin_recorte", "—"))),
            ("Probabilidad de desplazamiento", f"{float(transform.get('probabilidad_desplazamiento', 0))*100:.0f}%"),
            ("Probabilidad de cambio de píxel", f"{float(transform.get('probabilidad_cambio_pixel', 0))*100:.0f}%"),
            ("Máximo de píxeles editados", str(transform.get("maximo_pixeles_editados_por_muestra", "—"))),
        ]
        grid = QGridLayout()
        grid.setSpacing(9)
        for index, (name, value) in enumerate(transform_items):
            card = make_card(object_name="glossaryCard")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(11, 9, 11, 9)
            key = QLabel(name)
            key.setObjectName("metricTitle")
            val_label = QLabel(value)
            val_label.setObjectName("definitionTerm")
            val_label.setWordWrap(True)
            layout.addWidget(key)
            layout.addWidget(val_label)
            grid.addWidget(card, index // 3, index % 3)
        transform_layout.addLayout(grid)
        root.addWidget(transform_card)

        lower = QHBoxLayout()
        lower.setSpacing(12)
        table_card = make_card(object_name="panelCard")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(13, 12, 13, 12)
        table_layout.addWidget(section_title("Distribución de las 36 clases"))
        table = QTableWidget()
        rows = []
        for item in meta.get("clases", []):
            rows.append([
                item.get("caracter", ""),
                str(item.get("etiqueta", "")),
                f"0x{int(item.get('direccion_real', 0)):03X}",
                str(item.get("muestras_entrenamiento", 0)),
                str(item.get("muestras_validacion", 0)),
                str(item.get("muestras_prueba", 0)),
                str(item.get("matrices_unicas_totales", 0)),
            ])
        fill_table(table, ["Carácter", "Clase", "Dirección", "Train", "Val", "Test", "Total"], rows)
        table.setMinimumHeight(480)
        table_layout.addWidget(table)
        lower.addWidget(table_card, 3)

        preview_card = make_card(object_name="panelCard")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(13, 12, 13, 12)
        preview_layout.addWidget(section_title("Patrones originales EPROM"))
        self.pattern_selector = QComboBox()
        for item in self.data.classes:
            self.pattern_selector.addItem(
                f"{item['caracter']} · clase {item['etiqueta']}", item
            )
        self.pattern_preview = PatternPreview(cell_size=18)
        self.pattern_info = QLabel("Selecciona un carácter.")
        self.pattern_info.setObjectName("hintLabel")
        self.pattern_info.setWordWrap(True)
        self.pattern_selector.currentIndexChanged.connect(self.update_pattern_preview)
        preview_layout.addWidget(self.pattern_selector)
        preview_layout.addWidget(self.pattern_preview, alignment=Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self.pattern_info)
        preview_layout.addStretch()
        lower.addWidget(preview_card, 1)
        root.addLayout(lower)

        dep = meta.get("depuracion", {})
        duplicates = meta.get("duplicados_entre_conjuntos", {})
        note = make_card(object_name="noteCard")
        note_layout = QVBoxLayout(note)
        note_layout.setContentsMargins(15, 12, 15, 12)
        note_layout.addWidget(section_title("Depuración e integridad de los conjuntos"))
        note_text = QLabel(
            f"Matrices ambiguas descartadas: {dep.get('ambiguas_descartadas', '—')} · "
            f"Conflictos con patrones originales: {dep.get('conflictos_con_original', '—')} · "
            f"Variantes eliminadas: {dep.get('variantes_eliminadas', '—')}"
        )
        note_text.setObjectName("bodyText")
        note_text.setWordWrap(True)
        duplicate_text = QLabel(
            "Duplicados entre conjuntos: " + " · ".join(f"{key}: {value}" for key, value in duplicates.items())
        )
        duplicate_text.setObjectName("bodyText")
        duplicate_text.setWordWrap(True)
        originals = meta.get("originales", {})
        original_text = QLabel(
            f"Patrones originales incluidos en entrenamiento: {originals.get('incluidos_en_entrenamiento', '—')} · "
            f"Validación: {originals.get('incluidos_en_validacion', '—')} · "
            f"Prueba: {originals.get('incluidos_en_prueba', '—')}"
        )
        original_text.setObjectName("bodyText")
        note_layout.addWidget(note_text)
        note_layout.addWidget(duplicate_text)
        note_layout.addWidget(original_text)
        root.addWidget(note)

        if self.data.classes:
            self.update_pattern_preview(0)
        return page

    def _build_emulator_tab(self):
        page = QWidget()
        root = QVBoxLayout(page)
        root.setContentsMargins(14, 14, 14, 16)
        card = make_card(object_name="pendingCard")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.addWidget(section_title("Dataset de la CNN emuladora"))
        message = QLabel(
            "Todavía no existe un dataset definitivo de emulación en este proyecto. "
            "Cuando se genere y se utilice realmente para entrenar la tercera CNN, "
            "esta pestaña permitirá consultar sus matrices, direcciones asignadas, "
            "clases, empates y divisiones de entrenamiento, validación y prueba. "
            "No se mostrarán registros como entrenados si aún no se han utilizado."
        )
        message.setObjectName("bodyText")
        message.setWordWrap(True)
        layout.addWidget(message)
        root.addWidget(card)
        root.addStretch()
        return page

    def update_pattern_preview(self, index):
        if index < 0 or index >= len(self.data.classes):
            return
        item = self.data.classes[index]
        self.pattern_preview.set_matrix(item["matriz"])
        self.pattern_info.setText(
            f"Carácter: {item['caracter']} · Clase: {item['etiqueta']} · "
            f"Dirección codificada: {item.get('direccion_codificada', '—')} · "
            f"Dirección real: {item.get('direccion_real', '—')} (0x{int(item['direccion_real']):03X})"
        )
