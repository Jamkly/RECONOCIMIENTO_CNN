from __future__ import annotations

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QComboBox, QTableWidget, QTableWidgetItem, QFrame
)

from ..servicios.datos import ProjectData, PATHS
from .componentes import make_card, metric_card, page_heading, section_title, fill_table


class PatternPreview(QWidget):
    def __init__(self):
        super().__init__()
        layout = QGridLayout(self)
        layout.setSpacing(4)
        self.cells = []
        for r in range(8):
            row = []
            for c in range(8):
                cell = QLabel("0")
                cell.setFixedSize(25, 25)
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


class DatosPage(QWidget):
    def __init__(self):
        super().__init__()
        self.data = ProjectData()
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(17)
        root.addLayout(page_heading(
            "Datos y trazabilidad",
            "Procedencia, criterios de generación, distribución de clases y patrones originales utilizados por las CNN de reconocimiento."
        ))

        meta = self.data.metadata
        cards = QGridLayout()
        cards.setSpacing(12)
        cards.addWidget(metric_card(
            "Patrones únicos", f"{meta.get('total_muestras_unicas', 6561):,}",
            "Banco depurado antes de dividir los conjuntos", "blue"
        ), 0, 0)
        cards.addWidget(metric_card(
            "Entrenamiento", f"{meta.get('muestras_entrenamiento', 4575):,}",
            "70 % objetivo", "blue"
        ), 0, 1)
        cards.addWidget(metric_card(
            "Validación", f"{meta.get('muestras_validacion', 966):,}",
            "15 % objetivo", "cyan"
        ), 0, 2)
        cards.addWidget(metric_card(
            "Prueba", f"{meta.get('muestras_prueba', 1020):,}",
            "15 % objetivo", "green"
        ), 0, 3)
        root.addLayout(cards)

        source_card = make_card(object_name="noteCard")
        source_layout = QVBoxLayout(source_card)
        source_layout.setContentsMargins(17, 13, 17, 13)
        source_layout.addWidget(section_title("Procedencia y método"))
        source_layout.addWidget(QLabel(
            f"Origen: {meta.get('origen', 'No especificado')} · "
            f"Dimensión: {meta.get('dimension', [8, 8])} · "
            f"Orden de bits: {meta.get('orden_bits', 'No especificado')}"
        ))
        source_layout.addWidget(QLabel(
            f"Método: {meta.get('metodo', 'No disponible')}"
        ))
        root.addWidget(source_card)

        transform = meta.get("transformaciones", {})
        transform_card = make_card(object_name="panelCard")
        transform_layout = QVBoxLayout(transform_card)
        transform_layout.setContentsMargins(17, 13, 17, 13)
        transform_layout.addWidget(section_title("Criterios de generación registrados"))
        transform_lines = [
            f"Desplazamiento máximo: {transform.get('desplazamiento_maximo', '—')} casillas",
            f"Desplazamientos sin recorte: {transform.get('desplazamiento_sin_recorte', '—')}",
            f"Probabilidad de desplazamiento: {float(transform.get('probabilidad_desplazamiento', 0))*100:.0f}%",
            f"Probabilidad de cambio de píxel: {float(transform.get('probabilidad_cambio_pixel', 0))*100:.0f}%",
            f"Máximo de píxeles editados por muestra: {transform.get('maximo_pixeles_editados_por_muestra', '—')}",
        ]
        transform_row = QHBoxLayout()
        for line in transform_lines:
            label = QLabel(line)
            label.setObjectName("bodyText")
            label.setWordWrap(True)
            transform_row.addWidget(label, 1)
        transform_layout.addLayout(transform_row)
        root.addWidget(transform_card)

        lower = QHBoxLayout()
        lower.setSpacing(14)

        table_card = make_card(object_name="panelCard")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(15, 14, 15, 14)
        table_layout.addWidget(section_title("Distribución de las 36 clases"))
        self.class_table = QTableWidget()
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
        fill_table(
            self.class_table,
            ["Carácter", "Clase", "Dirección", "Train", "Val", "Test", "Total"],
            rows
        )
        self.class_table.setMinimumHeight(420)
        table_layout.addWidget(self.class_table)
        lower.addWidget(table_card, 3)

        preview_card = make_card(object_name="panelCard")
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(15, 14, 15, 14)
        preview_layout.addWidget(section_title("Patrones originales EPROM"))
        self.pattern_selector = QComboBox()
        for item in self.data.classes:
            self.pattern_selector.addItem(
                f"{item['caracter']} · clase {item['etiqueta']}", item
            )
        self.preview = PatternPreview()
        self.pattern_info = QLabel("Selecciona un carácter.")
        self.pattern_info.setObjectName("hintLabel")
        self.pattern_info.setWordWrap(True)
        self.pattern_selector.currentIndexChanged.connect(self.update_preview)
        preview_layout.addWidget(self.pattern_selector)
        preview_layout.addWidget(self.preview, alignment=Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self.pattern_info)
        preview_layout.addStretch()
        lower.addWidget(preview_card, 1)
        root.addLayout(lower, 1)

        dep = meta.get("depuracion", {})
        duplicates = meta.get("duplicados_entre_conjuntos", {})
        note = make_card(object_name="noteCard")
        note_layout = QVBoxLayout(note)
        note_layout.setContentsMargins(16, 12, 16, 12)
        note_layout.addWidget(section_title("Controles de depuración"))
        note_layout.addWidget(QLabel(
            f"Ambiguas descartadas: {dep.get('ambiguas_descartadas', '—')} · "
            f"Conflictos con originales: {dep.get('conflictos_con_original', '—')} · "
            f"Variantes eliminadas: {dep.get('variantes_eliminadas', '—')}"
        ))
        note_layout.addWidget(QLabel(
            "Duplicados entre conjuntos: "
            + " · ".join(f"{k}: {v}" for k, v in duplicates.items())
        ))
        root.addWidget(note)

        if self.data.classes:
            self.update_preview(0)

    def update_preview(self, index):
        if index < 0 or index >= len(self.data.classes):
            return
        item = self.data.classes[index]
        self.preview.set_matrix(item["matriz"])
        self.pattern_info.setText(
            f"Carácter: {item['caracter']} · Clase: {item['etiqueta']} · "
            f"Dirección codificada: {item.get('direccion_codificada', '—')} · "
            f"Dirección real: 0x{int(item['direccion_real']):03X}"
        )
