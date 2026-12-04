from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QFrame, QProgressBar, QScrollArea
)

from ..servicios.datos import ProjectData
from .componentes import make_card, metric_card, page_heading, section_title


GROUP_INFO = {
    "desplazamiento_1_recto": (
        "Desplazamiento de 1 casilla en horizontal o vertical, sin recortar el carácter."
    ),
    "desplazamiento_1_diagonal": (
        "Desplazamiento simultáneo de 1 casilla horizontal y 1 vertical."
    ),
    "desplazamiento_2_recto": (
        "Desplazamiento de 2 casillas en una dirección horizontal o vertical."
    ),
    "desplazamiento_2_diagonal": (
        "Desplazamiento simultáneo de 2 casillas en horizontal y vertical. No se obtuvieron muestras únicas."
    ),
    "alteracion_1_pixel": (
        "Se cambia el estado de un píxel: un 0 pasa a 1 o un 1 pasa a 0."
    ),
    "alteracion_2_pixel": (
        "Se modifican dos posiciones de la matriz para medir sensibilidad a pequeños errores."
    ),
    "alteracion_3_pixel": (
        "Se modifican tres posiciones de la matriz; la perturbación es más intensa."
    ),
    "segmento_eliminado_2_pixeles": (
        "Se apagan dos píxeles que estaban activos, simulando pérdida de trazos."
    ),
    "segmento_eliminado_3_pixeles": (
        "Se apagan tres píxeles activos; puede alterarse más la forma del carácter."
    ),
    "desplazamiento_1_mas_1_pixel": (
        "Se desplaza 1 casilla y, además, se modifica 1 píxel."
    ),
    "desplazamiento_2_mas_1_pixel": (
        "Se desplaza 2 casillas y, además, se modifica 1 píxel."
    ),
}

GROUP_LABELS = {
    "desplazamiento_1_recto": "Desplazamiento de 1 casilla · recto",
    "desplazamiento_1_diagonal": "Desplazamiento de 1 casilla · diagonal",
    "desplazamiento_2_recto": "Desplazamiento de 2 casillas · recto",
    "desplazamiento_2_diagonal": "Desplazamiento de 2 casillas · diagonal",
    "alteracion_1_pixel": "Alteración de 1 píxel",
    "alteracion_2_pixel": "Alteración de 2 píxeles",
    "alteracion_3_pixel": "Alteración de 3 píxeles",
    "segmento_eliminado_2_pixeles": "Eliminación de 2 píxeles activos",
    "segmento_eliminado_3_pixeles": "Eliminación de 3 píxeles activos",
    "desplazamiento_1_mas_1_pixel": "Desplazamiento 1 casilla + 1 píxel",
    "desplazamiento_2_mas_1_pixel": "Desplazamiento 2 casillas + 1 píxel",
}


def percent_bar(value, color):
    bar = QProgressBar()
    bar.setRange(0, 1000)
    bar.setValue(max(0, min(1000, int(value * 1000))))
    bar.setFormat(f"{value * 100:.2f}%")
    bar.setFixedHeight(19)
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
        root.setSpacing(15)
        root.addLayout(page_heading(
            "Pruebas de robustez",
            "Se mide cuánto conservan las CNN su capacidad de reconocer caracteres cuando la matriz 8×8 presenta modificaciones controladas."
        ))

        report = self.data.robustness
        models = report.get("resultados_modelos", {})
        compact = models.get("COMPACTA", {}).get("global", {})
        deep = models.get("PROFUNDA", {}).get("global", {})
        total = int(report.get("muestras_finales_totales", 0))
        compact_acc = float(compact.get("accuracy", 0))
        deep_acc = float(deep.get("accuracy", 0))
        delta = (deep_acc - compact_acc) * 100

        summary = QGridLayout()
        summary.setSpacing(10)
        summary.addWidget(metric_card(
            "Matrices nuevas evaluadas", f"{total:,}",
            "Las mismas entradas para las dos CNN", "blue"
        ), 0, 0)
        summary.addWidget(metric_card(
            "CNN compacta", f"{compact_acc*100:.2f}%",
            f"Macro F1: {compact.get('macro_f1_clases_presentes', 0)*100:.2f}%", "blue"
        ), 0, 1)
        summary.addWidget(metric_card(
            "CNN profunda", f"{deep_acc*100:.2f}%",
            f"Macro F1: {deep.get('macro_f1_clases_presentes', 0)*100:.2f}%", "green"
        ), 0, 2)
        summary.addWidget(metric_card(
            "Diferencia global", f"{delta:+.2f} pp",
            "Ventaja de accuracy de la profunda", "cyan"
        ), 0, 3)
        root.addLayout(summary)

        explanation = make_card(object_name="noteCard")
        explanation_layout = QVBoxLayout(explanation)
        explanation_layout.setContentsMargins(15, 12, 15, 12)
        explanation_layout.addWidget(section_title("¿Qué estamos comprobando?"))
        explanation_text = QLabel(
            "En lugar de volver a probar únicamente las matrices originales, se generan "
            "versiones modificadas a partir de muestras reservadas del conjunto X_test. "
            "Las matrices resultantes se comparan con las predicciones de ambas CNN para "
            "observar qué tipos de cambios afectan más al reconocimiento."
        )
        explanation_text.setObjectName("bodyText")
        explanation_text.setWordWrap(True)
        explanation_layout.addWidget(explanation_text)
        root.addWidget(explanation)

        root.addWidget(section_title("Resultados por tipo de prueba"))
        header = QGridLayout()
        header.setContentsMargins(8, 0, 8, 0)
        header.setColumnStretch(0, 4)
        header.setColumnStretch(1, 3)
        header.setColumnStretch(2, 3)
        header.setColumnStretch(3, 1)
        for col, text in enumerate(("TIPO DE MODIFICACIÓN", "CNN COMPACTA", "CNN PROFUNDA", "MUESTRAS")):
            label = QLabel(text)
            label.setObjectName("tableHeader")
            header.addWidget(label, 0, col)
        root.addLayout(header)

        compact_groups = models.get("COMPACTA", {}).get("por_grupo", {})
        deep_groups = models.get("PROFUNDA", {}).get("por_grupo", {})
        for key, label_text in GROUP_LABELS.items():
            c = compact_groups.get(key, {})
            d = deep_groups.get(key, {})
            row = make_card(object_name="robustRow")
            row_layout = QGridLayout(row)
            row_layout.setContentsMargins(12, 8, 12, 8)
            row_layout.setHorizontalSpacing(12)
            row_layout.setVerticalSpacing(4)
            row_layout.setColumnStretch(0, 4)
            row_layout.setColumnStretch(1, 3)
            row_layout.setColumnStretch(2, 3)
            row_layout.setColumnStretch(3, 1)

            name_block = QWidget()
            name_layout = QVBoxLayout(name_block)
            name_layout.setContentsMargins(0, 0, 0, 0)
            name_layout.setSpacing(3)
            name = QLabel(label_text)
            name.setObjectName("robustGroupName")
            name.setWordWrap(True)
            detail = QLabel(GROUP_INFO[key])
            detail.setObjectName("hintLabel")
            detail.setWordWrap(True)
            name_layout.addWidget(name)
            name_layout.addWidget(detail)
            row_layout.addWidget(name_block, 0, 0)

            for col, item, color in ((1, c, "#3B82F6"), (2, d, "#0D9488")):
                value = item.get("accuracy")
                if value is None:
                    missing = QLabel("No evaluado")
                    missing.setObjectName("hintLabel")
                    missing.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    row_layout.addWidget(missing, 0, col)
                else:
                    row_layout.addWidget(percent_bar(float(value), color), 0, col)

            samples = int(c.get("muestras", d.get("muestras", 0)))
            sample_label = QLabel(str(samples))
            sample_label.setObjectName("sampleCount")
            sample_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row_layout.addWidget(sample_label, 0, 3)
            root.addWidget(row)

        method = make_card(object_name="noteCard")
        method_layout = QVBoxLayout(method)
        method_layout.setContentsMargins(15, 12, 15, 12)
        method_layout.addWidget(section_title("Cómo se construyó esta evaluación"))
        method_lines = [
            f"Matrices base tomadas de X_test: {report.get('cantidad_bases_test', 0):,}.",
            f"Matrices ya presentes en train, validación o prueba excluidas: {report.get('cantidad_matrices_conocidas_excluidas', 0):,}.",
            f"Matrices ambiguas descartadas: {report.get('matrices_ambiguas_descartadas', 0)} · "
            f"Duplicados entre grupos descartados: {report.get('duplicados_misma_clase_entre_grupos', 0)}.",
            f"Semilla de generación: {report.get('semilla', '—')} · Fecha: {report.get('fecha_generacion', '—')}.",
            "No se realizó entrenamiento, no se modificaron los modelos y no se alteró el dataset V3.",
        ]
        for text in method_lines:
            label = QLabel(text)
            label.setObjectName("bodyText")
            label.setWordWrap(True)
            method_layout.addWidget(label)
        root.addWidget(method)

        warning = make_card(object_name="warningCard")
        warning_layout = QVBoxLayout(warning)
        warning_layout.setContentsMargins(15, 12, 15, 12)
        warning_layout.addWidget(section_title("Cómo interpretar los resultados"))
        warning_text = QLabel(
            "Estas pruebas utilizan perturbaciones sintéticas nuevas derivadas de X_test; "
            "no son capturas de cámara ni mediciones del hardware. Las etiquetas se heredan "
            "de la matriz base. Cuando se eliminan varios píxeles, la forma del carácter puede "
            "cambiar y la etiqueta heredada debe interpretarse con cautela. El desplazamiento "
            "diagonal de dos casillas no produjo muestras únicas (0 muestras), por lo que aparece "
            "como «No evaluado» y no como 0 % de accuracy."
        )
        warning_text.setObjectName("bodyText")
        warning_text.setWordWrap(True)
        warning_layout.addWidget(warning_text)
        root.addWidget(warning)
        root.addStretch()
        scroll.setWidget(content)
