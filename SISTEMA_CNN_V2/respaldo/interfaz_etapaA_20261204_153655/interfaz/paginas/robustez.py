from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout, QFrame, QProgressBar

from ..servicios.datos import ProjectData
from .componentes import make_card, metric_card, page_heading, section_title


GROUP_LABELS = {
    "desplazamiento_1_recto": "Desplazamiento 1 casilla · recto",
    "desplazamiento_1_diagonal": "Desplazamiento 1 casilla · diagonal",
    "desplazamiento_2_recto": "Desplazamiento 2 casillas · recto",
    "desplazamiento_2_diagonal": "Desplazamiento 2 casillas · diagonal",
    "alteracion_1_pixel": "Alteración de 1 píxel",
    "alteracion_2_pixel": "Alteración de 2 píxeles",
    "alteracion_3_pixel": "Alteración de 3 píxeles",
    "segmento_eliminado_2_pixeles": "Eliminación de 2 píxeles",
    "segmento_eliminado_3_pixeles": "Eliminación de 3 píxeles",
    "desplazamiento_1_mas_1_pixel": "Desplazamiento 1 + 1 píxel",
    "desplazamiento_2_mas_1_pixel": "Desplazamiento 2 + 1 píxel",
}


def percent_bar(value, color):
    bar = QProgressBar()
    bar.setRange(0, 1000)
    bar.setValue(int(value * 1000))
    bar.setFormat(f"{value*100:.2f}%")
    bar.setFixedHeight(20)
    bar.setStyleSheet(
        "QProgressBar { background:#E8EDF4; border:0; border-radius:8px; "
        "color:#263449; text-align:center; font-size:10px; }"
        f"QProgressBar::chunk {{ background:{color}; border-radius:8px; }}"
    )
    return bar


class RobustezPage(QWidget):
    def __init__(self):
        super().__init__()
        self.data = ProjectData()
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(17)
        root.addLayout(page_heading(
            "Pruebas de robustez",
            "Comparación de las CNN ante matrices nuevas con desplazamientos, alteraciones de píxeles y eliminación de segmentos."
        ))

        report = self.data.robustness
        models = report.get("resultados_modelos", {})
        compact = models.get("COMPACTA", {}).get("global", {})
        deep = models.get("PROFUNDA", {}).get("global", {})
        total = report.get("muestras_finales_totales", 0)

        cards = QGridLayout()
        cards.setSpacing(12)
        cards.addWidget(metric_card(
            "Matrices evaluadas", f"{total:,}",
            "Mismas entradas para ambas arquitecturas", "blue"
        ), 0, 0)
        cards.addWidget(metric_card(
            "CNN compacta", f"{compact.get('accuracy', 0)*100:.2f}%",
            f"Macro F1: {compact.get('macro_f1_clases_presentes', 0)*100:.2f}%", "blue"
        ), 0, 1)
        cards.addWidget(metric_card(
            "CNN profunda", f"{deep.get('accuracy', 0)*100:.2f}%",
            f"Macro F1: {deep.get('macro_f1_clases_presentes', 0)*100:.2f}%", "green"
        ), 0, 2)
        cards.addWidget(metric_card(
            "Diferencia", f"{(deep.get('accuracy', 0)-compact.get('accuracy', 0))*100:+.2f} pp",
            "Ventaja de accuracy de la profunda", "cyan"
        ), 0, 3)
        root.addLayout(cards)

        root.addWidget(section_title("Comparación por tipo de alteración"))
        header = QHBoxLayout()
        for text, width in (("TIPO DE PRUEBA", 3), ("CNN COMPACTA", 3), ("CNN PROFUNDA", 3), ("MUESTRAS", 1)):
            label = QLabel(text)
            label.setObjectName("tableHeader")
            header.addWidget(label, width)
        root.addLayout(header)

        compact_groups = models.get("COMPACTA", {}).get("por_grupo", {})
        deep_groups = models.get("PROFUNDA", {}).get("por_grupo", {})
        for key, label_text in GROUP_LABELS.items():
            c = compact_groups.get(key, {})
            d = deep_groups.get(key, {})
            row = make_card(object_name="robustRow")
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(12, 8, 12, 8)
            name = QLabel(label_text)
            name.setObjectName("robustGroupName")
            row_layout.addWidget(name, 3)

            for item, color in ((c, "#3B82F6"), (d, "#0D9488")):
                value = item.get("accuracy")
                if value is None:
                    missing = QLabel("No evaluado")
                    missing.setObjectName("hintLabel")
                    row_layout.addWidget(missing, 3)
                else:
                    row_layout.addWidget(percent_bar(float(value), color), 3)

            samples = QLabel(str(c.get("muestras", d.get("muestras", 0))))
            samples.setObjectName("sampleCount")
            samples.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row_layout.addWidget(samples, 1)
            root.addWidget(row)

        note = make_card(object_name="warningCard")
        note_layout = QVBoxLayout(note)
        note_layout.setContentsMargins(16, 13, 16, 13)
        title = QLabel("Nota metodológica")
        title.setObjectName("sectionTitle")
        detail = QLabel(
            "La evaluación se generó a partir de matrices derivadas de X_test y se "
            "excluyeron matrices ya presentes en entrenamiento, validación y prueba. "
            "No se realizó entrenamiento ni se modificaron modelos o dataset. "
            "El desplazamiento diagonal de dos casillas no obtuvo muestras únicas, "
            "por lo que figura como «No evaluado» y no como un resultado de 0 %."
        )
        detail.setObjectName("bodyText")
        detail.setWordWrap(True)
        note_layout.addWidget(title)
        note_layout.addWidget(detail)
        root.addWidget(note)
        root.addStretch()
