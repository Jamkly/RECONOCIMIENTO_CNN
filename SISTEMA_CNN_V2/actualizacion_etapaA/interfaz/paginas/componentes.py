from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame, QLabel, QVBoxLayout, QPushButton, QProgressBar,
    QTableWidget, QTableWidgetItem, QHeaderView, QSizePolicy
)


class ResponsiveImageLabel(QLabel):
    """Muestra una imagen ajustada al ancho disponible sin forzar desbordamiento."""

    def __init__(self, path, max_height=360, min_height=150, parent=None):
        super().__init__(parent)
        self._source_pixmap = QPixmap(str(path)) if path and path.exists() else QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(0, min_height)
        self.setMaximumHeight(max_height)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setObjectName("responsiveImage")
        if self._source_pixmap.isNull():
            self.setText("Imagen no disponible en la ruta del proyecto.")
            self.setObjectName("emptyState")
        else:
            self._refresh_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_pixmap()

    def _refresh_pixmap(self):
        if self._source_pixmap.isNull():
            return
        available = self.contentsRect().size()
        if available.width() <= 0 or available.height() <= 0:
            return
        scaled = self._source_pixmap.scaled(
            available,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.setPixmap(scaled)


def make_card(parent=None, object_name="card"):
    frame = QFrame(parent)
    frame.setObjectName(object_name)
    frame.setFrameShape(QFrame.Shape.NoFrame)
    return frame


def page_heading(title: str, subtitle: str):
    box = QVBoxLayout()
    box.setSpacing(5)
    title_label = QLabel(title)
    title_label.setObjectName("pageTitle")
    subtitle_label = QLabel(subtitle)
    subtitle_label.setObjectName("pageSubtitle")
    subtitle_label.setWordWrap(True)
    box.addWidget(title_label)
    box.addWidget(subtitle_label)
    return box


def metric_card(title: str, value: str, caption: str = "", accent: str = "blue"):
    frame = make_card(object_name="metricCard")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(6)

    title_label = QLabel(title.upper())
    title_label.setObjectName("metricTitle")
    value_label = QLabel(value)
    value_label.setObjectName("metricValue")
    value_label.setProperty("accent", accent)
    caption_label = QLabel(caption)
    caption_label.setObjectName("metricCaption")
    caption_label.setWordWrap(True)

    layout.addWidget(title_label)
    layout.addWidget(value_label)
    layout.addWidget(caption_label)
    return frame


def section_title(text: str):
    label = QLabel(text)
    label.setObjectName("sectionTitle")
    return label


def configure_table(table: QTableWidget):
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
    table.setSortingEnabled(False)
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.horizontalHeader().setMinimumSectionSize(52)
    table.setWordWrap(True)
    table.setObjectName("dataTable")


def fill_table(table: QTableWidget, headers: list[str], rows: list[list[str]]):
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, c, item)
    configure_table(table)
    table.resizeRowsToContents()


def progress_bar(value: float, color: str = "#3B82F6"):
    bar = QProgressBar()
    bar.setRange(0, 1000)
    bar.setValue(max(0, min(1000, int(value * 10))))
    bar.setFormat(f"{value:.2f}%")
    bar.setTextVisible(True)
    bar.setFixedHeight(18)
    bar.setStyleSheet(
        "QProgressBar { background:#E9EEF5; border:0; border-radius:8px; "
        "color:#263449; text-align:center; font-size:10px; }"
        f"QProgressBar::chunk {{ background:{color}; border-radius:8px; }}"
    )
    return bar


def image_label(path, max_height=360, min_height=150):
    return ResponsiveImageLabel(path, max_height=max_height, min_height=min_height)
