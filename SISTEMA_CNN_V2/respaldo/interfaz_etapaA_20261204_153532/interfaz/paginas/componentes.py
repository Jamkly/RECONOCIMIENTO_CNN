from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame, QLabel, QVBoxLayout, QHBoxLayout, QPushButton,
    QProgressBar, QTableWidget, QTableWidgetItem, QWidget,
    QHeaderView, QSizePolicy
)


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
    layout.setContentsMargins(18, 16, 18, 16)
    layout.setSpacing(7)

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
    table.verticalHeader().setVisible(False)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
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


def image_label(path, max_height=270):
    label = QLabel()
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setMinimumHeight(130)
    label.setMaximumHeight(max_height)
    label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
    if path and path.exists():
        pixmap = QPixmap(str(path))
        if not pixmap.isNull():
            label.setPixmap(
                pixmap.scaled(
                    1100, max_height,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
            )
            return label
    label.setText("Gráfica no disponible en la ruta del proyecto.")
    label.setObjectName("emptyState")
    return label
