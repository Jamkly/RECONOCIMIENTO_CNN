from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter, QColor, QPixmap, QIcon
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QComboBox, QTableWidget, QFrame, QTabWidget, QSpinBox,
    QScrollArea, QPushButton, QStackedWidget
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


class EmulatorDatasetExplorer(QWidget):
    """Explorador de solo lectura del dataset sintético usado por la emuladora."""

    def __init__(self, data: ProjectData):
        super().__init__()
        self.data = data
        self.dataset = data.load_emulator_split()
        self.current_indices = np.asarray([], dtype=np.int64)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 16)
        root.setSpacing(12)

        if self.dataset is None or not data.emulator_mapping_valid:
            unavailable = make_card(object_name="warningCard")
            layout = QVBoxLayout(unavailable)
            layout.setContentsMargins(16, 14, 16, 14)
            layout.addWidget(section_title("Dataset de la emuladora no disponible"))
            message = QLabel(
                "No se pudo leer el split B3 del dataset o el mapa de sus 36 clases. "
                "Verifica que existan dataset_emuladora_split_v1.npz, "
                "metadatos_split_emuladora_v1.json y mapa_clases_emuladora_v1.json "
                "en sus rutas originales. No se mostrarán muestras inventadas."
            )
            message.setObjectName("bodyText")
            message.setWordWrap(True)
            layout.addWidget(message)
            root.addWidget(unavailable)
            root.addStretch()
            return

        pilot = data.emulator_pilot_summary
        split_meta = data.emulator_split_metadata
        counts = split_meta.get("cantidades", {})
        total = int(counts.get("total", pilot.get("cantidad_muestras", 0)))
        train = int(counts.get("entrenamiento", 0))
        val = int(counts.get("validacion", 0))
        test = int(counts.get("prueba_reservada", 0))

        intro = QLabel(
            "Este explorador muestra las matrices sintéticas utilizadas para entrenar y evaluar "
            "la CNN emuladora. Las etiquetas se obtuvieron aplicando el comparador matemático "
            "a cada matriz aleatoria; no son capturas de cámara ni lecturas del hardware físico."
        )
        intro.setObjectName("bodyText")
        intro.setWordWrap(True)
        root.addWidget(intro)

        cards = QGridLayout()
        cards.setSpacing(9)
        cards.addWidget(metric_card("Matrices del dataset", f"{total:,}", "Registros sintéticos generados", "blue"), 0, 0)
        cards.addWidget(metric_card("Entrenamiento", f"{train:,}", f"{train/total*100:.1f}% del total" if total else "—", "blue"), 0, 1)
        cards.addWidget(metric_card("Validación", f"{val:,}", f"{val/total*100:.1f}% del total" if total else "—", "cyan"), 0, 2)
        cards.addWidget(metric_card("Prueba reservada", f"{test:,}", f"{test/total*100:.1f}% del total" if total else "—", "green"), 0, 3)
        root.addLayout(cards)

        source = pilot.get("procedencia", {})
        labeling = pilot.get("etiquetado", {})
        ties = pilot.get("empates", {})
        distance = pilot.get("distancia_hamming_minima", {})
        source_card = make_card(object_name="noteCard")
        source_layout = QVBoxLayout(source_card)
        source_layout.setContentsMargins(15, 12, 15, 12)
        source_layout.addWidget(section_title("Procedencia y criterio de etiquetado"))
        details = [
            f"Origen: {source.get('descripcion', 'Matrices aleatorias generadas por software.')}",
            f"Distribución de entrada: {source.get('distribucion_entrada', 'No registrada.')}",
            f"Semilla de generación: {source.get('semilla', '—')} · Matrices únicas: {pilot.get('cantidad_matrices_unicas', '—'):,} · Duplicados: {pilot.get('duplicados_de_entrada', '—')}",
            f"Etiquetado: {labeling.get('algoritmo', 'No registrado.')}",
            f"Desempate: {labeling.get('criterio_desempate', 'No registrado.')}",
            f"Empates: {int(ties.get('cantidad', 0)):,} ({float(ties.get('porcentaje', 0)):.3f}%) · Sin empate: {int(ties.get('sin_empate', 0)):,} · Distancia mínima media: {float(distance.get('media', 0)):.3f} bits",
        ]
        for line in details:
            label = QLabel(line)
            label.setObjectName("bodyText")
            label.setWordWrap(True)
            source_layout.addWidget(label)
        root.addWidget(source_card)

        split_note = QLabel(
            "División registrada: 70% entrenamiento, 15% validación y 15% prueba. "
            "El conjunto de prueba permaneció reservado: no se utilizó para ajustar ni seleccionar el modelo. "
            "La selección entre variantes se realizó con métricas de validación."
        )
        split_note.setObjectName("hintLabel")
        split_note.setWordWrap(True)
        root.addWidget(split_note)

        controls_card = make_card(object_name="panelCard")
        controls = QGridLayout(controls_card)
        controls.setContentsMargins(14, 12, 14, 12)
        controls.setHorizontalSpacing(12)
        controls.setVerticalSpacing(7)

        controls.addWidget(QLabel("Subconjunto"), 0, 0)
        self.split_selector = QComboBox()
        self.split_selector.addItem("Entrenamiento", "train")
        self.split_selector.addItem("Validación", "val")
        self.split_selector.addItem("Prueba reservada", "test")
        controls.addWidget(self.split_selector, 1, 0)

        controls.addWidget(QLabel("Carácter / clase"), 0, 1)
        self.class_selector = QComboBox()
        for item in data.emulator_classes:
            self.class_selector.addItem(
                f"{item['caracter']} · clase {item['etiqueta']} · 0x{int(item['direccion_real']):03X}",
                int(item["etiqueta"])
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
        preview_row.setSpacing(13)
        matrix_card = make_card(object_name="panelCard")
        matrix_layout = QVBoxLayout(matrix_card)
        matrix_layout.setContentsMargins(14, 12, 14, 12)
        matrix_layout.addWidget(section_title("Matriz binaria 8×8"))
        self.preview = PatternPreview(cell_size=25)
        matrix_layout.addWidget(self.preview, alignment=Qt.AlignmentFlag.AlignCenter)
        self.sample_info = QLabel("Selecciona una muestra.")
        self.sample_info.setObjectName("bodyText")
        self.sample_info.setWordWrap(True)
        matrix_layout.addWidget(self.sample_info)
        self.sample_flags = QLabel("Distancia de Hamming: — · Empate: — · Patrones empatados: —")
        self.sample_flags.setObjectName("hintLabel")
        self.sample_flags.setWordWrap(True)
        matrix_layout.addWidget(self.sample_flags)
        preview_row.addWidget(matrix_card, 1)

        binary_card = make_card(object_name="noteCard")
        binary_layout = QVBoxLayout(binary_card)
        binary_layout.setContentsMargins(14, 12, 14, 12)
        binary_layout.addWidget(section_title("Representación de la muestra"))
        binary_layout.addWidget(QLabel("Filas binarias · MSB primero"))
        self.binary_rows = QLabel("—")
        self.binary_rows.setObjectName("binaryData")
        self.binary_rows.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        binary_layout.addWidget(self.binary_rows)
        binary_layout.addSpacing(7)
        binary_layout.addWidget(QLabel("8 bytes por matriz · hexadecimal"))
        self.hex_bytes = QLabel("—")
        self.hex_bytes.setObjectName("binaryData")
        self.hex_bytes.setWordWrap(True)
        self.hex_bytes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        binary_layout.addWidget(self.hex_bytes)
        binary_layout.addStretch()
        preview_row.addWidget(binary_card, 1)
        root.addLayout(preview_row)

        root.addWidget(section_title("Distribución de las 36 clases por subconjunto"))
        class_counts = split_meta.get("conteos_por_clase", {})
        train_counts = class_counts.get("entrenamiento", {})
        val_counts = class_counts.get("validacion", {})
        test_counts = class_counts.get("prueba_reservada", {})
        distribution_rows = []
        for item in data.emulator_classes:
            class_id = int(item["etiqueta"])
            key = str(class_id)
            distribution_rows.append([
                item.get("caracter", ""),
                str(class_id),
                f"0x{int(item.get('direccion_real', 0)):03X}",
                f"{int(train_counts.get(key, 0)):,}",
                f"{int(val_counts.get(key, 0)):,}",
                f"{int(test_counts.get(key, 0)):,}",
            ])
        distribution_card = make_card(object_name="panelCard")
        distribution_layout = QVBoxLayout(distribution_card)
        distribution_layout.setContentsMargins(12, 11, 12, 11)
        table = QTableWidget()
        fill_table(table, ["Carácter", "Clase", "Dirección EPROM", "Train", "Val", "Test"], distribution_rows)
        table.setMinimumHeight(470)
        distribution_layout.addWidget(table)
        root.addWidget(distribution_card)

        self.split_selector.currentIndexChanged.connect(self.refresh_samples)
        self.class_selector.currentIndexChanged.connect(self.refresh_samples)
        self.sample_selector.valueChanged.connect(self.show_sample)
        self.refresh_samples()

    def refresh_samples(self, *_):
        split = self.split_selector.currentData()
        y = self.dataset[f"y_{split}"]
        class_id = int(self.class_selector.currentData())
        self.current_indices = np.flatnonzero(y == class_id)
        count = int(len(self.current_indices))
        self.sample_selector.blockSignals(True)
        self.sample_selector.setRange(1, max(1, count))
        self.sample_selector.setValue(1)
        self.sample_selector.setEnabled(count > 0)
        self.sample_selector.blockSignals(False)
        self.count_label.setText(f"{count:,} muestras de esta clase en el subconjunto")
        self.show_sample()

    def show_sample(self, *_):
        if len(self.current_indices) == 0:
            self.sample_info.setText("No hay muestras de esta clase en el subconjunto seleccionado.")
            self.sample_flags.setText("Distancia de Hamming: — · Empate: — · Patrones empatados: —")
            self.binary_rows.setText("—")
            self.hex_bytes.setText("—")
            self.preview.set_matrix(np.zeros((8, 8), dtype=np.uint8))
            return

        split = self.split_selector.currentData()
        local_position = min(self.sample_selector.value() - 1, len(self.current_indices) - 1)
        sample_index = int(self.current_indices[local_position])
        matrix = np.asarray(self.dataset[f"X_{split}"][sample_index]).reshape(8, 8).astype(np.uint8)
        class_id = int(self.dataset[f"y_{split}"][sample_index])
        character = self.data.emulator_class_name(class_id)
        address = int(self.dataset[f"direccion_{split}"][sample_index])
        distance = int(self.dataset[f"distancia_{split}"][sample_index])
        tie = bool(self.dataset[f"empate_{split}"][sample_index])
        winners = int(self.dataset[f"ganadores_{split}"][sample_index])
        original_index = int(self.dataset[f"indices_{split}"][sample_index])

        self.preview.set_matrix(matrix)
        self.sample_info.setText(
            f"Subconjunto: {split.upper()} · Índice en split: {sample_index} · Índice original: {original_index} · "
            f"Muestra {local_position + 1:,} de {len(self.current_indices):,} · "
            f"Carácter: {character} · Clase: {class_id} · Dirección EPROM: {address} (0x{address:03X})"
        )
        self.sample_flags.setText(
            f"Distancia mínima de Hamming: {distance}/64 bits · "
            f"Empate: {'Sí' if tie else 'No'} · Patrones con distancia mínima: {winners}"
        )
        binary_lines = ["".join(str(int(bit)) for bit in row) for row in matrix]
        hex_lines = [f"{int(bits, 2):02X}" for bits in binary_lines]
        self.binary_rows.setText("\n".join(binary_lines))
        self.hex_bytes.setText("   ".join(hex_lines))


class GaleriaEPROM(QWidget):
    def __init__(self, data):
        super().__init__()
        self.setStyleSheet("QWidget { color: #E5EEF9; } QLabel { background: transparent; } QPushButton { background: #1C3048; color: #E5EEF9; border: 1px solid #36516D; border-radius: 8px; padding: 6px; } QPushButton:checked { background: #1769AA; border: 2px solid #38BDF8; }")
        root=QVBoxLayout(self)
        title=QLabel("36 símbolos · una memoria digital")
        title.setStyleSheet("font-size: 25px; font-weight: bold;")
        root.addWidget(title)
        intro=QLabel("Selecciona un símbolo para descubrir cómo sus 64 bits se convierten en ocho bytes consecutivos.")
        intro.setWordWrap(True)
        root.addWidget(intro)
        row=QHBoxLayout()
        root.addLayout(row)
        gallery=QGridLayout()
        gallery.setSpacing(6)
        row.addLayout(gallery, 3)
        self.buttons=[]
        self.items=list(data.classes)
        for i,item in enumerate(self.items):
            b=QPushButton(str(item["caracter"]))
            b.setCheckable(True)
            b.setMinimumHeight(70)
            pix=QPixmap(48,48); pix.fill(QColor("#13243B"))
            painter=QPainter(pix)
            painter.setPen(Qt.PenStyle.NoPen)
            for r,rr in enumerate(item["matriz"]):
                for col,v in enumerate(rr):
                    painter.setBrush(QColor("#38BDF8" if v else "#263A54"))
                    painter.drawRoundedRect(QRectF(col*6,r*6,5,5),1,1)
            painter.end()
            b.setIcon(QIcon(pix))
            b.setIconSize(pix.size())
            b.clicked.connect(lambda checked=False, j=i:self.select(j))
            gallery.addWidget(b,i//6,i%6)
            self.buttons.append(b)
        panel=QFrame()
        panel.setStyleSheet("QFrame { background: #13243B; border: 1px solid #36516D; border-radius: 12px; } QLabel { border: none; }")
        detail=QVBoxLayout(panel)
        row.addWidget(panel,2)
        self.heading=QLabel()
        self.heading.setStyleSheet("font-size: 28px; color: #38BDF8; font-weight: bold;")
        detail.addWidget(self.heading)
        self.info=QLabel(); self.info.setWordWrap(True)
        detail.addWidget(self.info)
        self.lines=[]
        for r in range(8):
            line=QLabel()
            line.setStyleSheet("font-family: Consolas; font-size: 15px; padding: 6px; color: #7DD3FC;")
            detail.addWidget(line)
            self.lines.append(line)
        self.footer=QLabel(); self.footer.setWordWrap(True)
        detail.addWidget(self.footer)
        detail.addStretch()
        note=QLabel("Representación de los patrones originales registrados en el proyecto. No es una lectura en vivo del chip. Cada fila ocupa un byte; el bit izquierdo es el más significativo (MSB).")
        note.setWordWrap(True)
        root.addWidget(note)
        if self.items: self.select(next((i for i,p in enumerate(self.items) if p["caracter"]=="A"),0))

    def select(self,i):
        p=self.items[i]
        for j,b in enumerate(self.buttons): b.setChecked(i==j)
        addr=int(p["direccion_real"])
        self.heading.setText(f'{p["caracter"]}  ·  0x{addr:03X}')
        self.info.setText(f'Clase {p["etiqueta"]} · Dirección base {addr} decimal · Código de clase {int(p["etiqueta"]):06b}')
        values=[]
        for r,rr in enumerate(p["matriz"]):
            bits="".join(str(int(v)) for v in rr)
            value=int(bits,2); values.append(value)
            self.lines[r].setText(f'0x{addr+r:03X}   {bits}   →   {value:02X}')
        self.footer.setText("8 bytes · 64 bits · HEX: "+" ".join(f"{v:02X}" for v in values))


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
        content.setStyleSheet("QWidget#pageContent { background: #091323; } QLabel#pageTitle { color: #F8FAFC; } QLabel#pageSubtitle { color: #B6C9DF; }")
        root = QVBoxLayout(content)
        root.setContentsMargins(28, 24, 28, 30)
        root.setSpacing(16)
        root.addLayout(page_heading(
            "Datos y trazabilidad",
            "Consulta por separado los datos de las CNN de reconocimiento y el dataset sintético utilizado por la CNN emuladora."
        ))

        gallery=GaleriaEPROM(self.data)
        root.addWidget(gallery)
        toggle=QPushButton("Explorar datasets y trazabilidad técnica")
        root.addWidget(toggle)
        technical=QWidget()
        technical_layout=QVBoxLayout(technical)
        technical_layout.setContentsMargins(0,0,0,0)
        root.addWidget(technical)
        technical.hide()
        def toggle_details():
            visible=technical.isHidden()
            technical.setVisible(visible)
            toggle.setText("Ocultar información técnica" if visible else "Explorar datasets y trazabilidad técnica")
        toggle.clicked.connect(toggle_details)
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
        technical_layout.addLayout(cards)

        tabs = QTabWidget()
        tabs.setObjectName("dataTabs")
        tabs.addTab(self._build_provenance_tab(meta), "Procedencia y distribución")
        tabs.addTab(DatasetExplorer(self.data), "Explorador de muestras")
        tabs.addTab(self._build_emulator_tab(), "Dataset emuladora · B3")
        technical_layout.addWidget(tabs)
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
        return EmulatorDatasetExplorer(self.data)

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
