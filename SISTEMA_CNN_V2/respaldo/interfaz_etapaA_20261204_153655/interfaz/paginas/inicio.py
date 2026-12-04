from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout, QFrame

from ..servicios.datos import ProjectData
from .componentes import make_card, metric_card, page_heading, section_title


class InicioPage(QWidget):
    def __init__(self):
        super().__init__()
        self.data = ProjectData()
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(20)
        root.addLayout(page_heading(
            "Panel general",
            "Sistema de reconocimiento inteligente de caracteres almacenados en una EPROM de 8 × 8 bits."
        ))

        evaluation = self.data.evaluation.get("resultados_modelos", {})
        compact = evaluation.get("COMPACTA", {})
        deep = evaluation.get("PROFUNDA", {})
        robust = self.data.robustness.get("resultados_modelos", {})
        robust_compact = robust.get("COMPACTA", {}).get("global", {})
        robust_deep = robust.get("PROFUNDA", {}).get("global", {})

        cards = QGridLayout()
        cards.setSpacing(14)
        cards.addWidget(metric_card(
            "Clases reconocibles", "36", "Dígitos 0–9 y letras A–Z", "blue"
        ), 0, 0)
        cards.addWidget(metric_card(
            "Entrada", "8 × 8", "Matriz binaria · 64 píxeles", "cyan"
        ), 0, 1)
        cards.addWidget(metric_card(
            "CNN compacta", f"{compact.get('accuracy', 0)*100:.2f}%",
            "Accuracy en el conjunto de prueba", "blue"
        ), 0, 2)
        cards.addWidget(metric_card(
            "CNN profunda", f"{deep.get('accuracy', 0)*100:.2f}%",
            "Accuracy en el conjunto de prueba", "green"
        ), 0, 3)
        root.addLayout(cards)

        hero = make_card(object_name="heroCard")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 22, 24, 22)
        left = QVBoxLayout()
        eyebrow = QLabel("RECONOCIMIENTO · CNN V3")
        eyebrow.setObjectName("eyebrow")
        headline = QLabel("Dos arquitecturas.\nUna misma entrada.")
        headline.setObjectName("heroTitle")
        headline.setWordWrap(True)
        description = QLabel(
            "Introduce una matriz, ejecuta ambas redes neuronales y compara sus "
            "predicciones, confianza y dirección EPROM. Los modelos existentes se "
            "utilizan en modo de inferencia: esta interfaz no los reentrena."
        )
        description.setObjectName("heroDescription")
        description.setWordWrap(True)
        left.addWidget(eyebrow)
        left.addWidget(headline)
        left.addWidget(description)
        hero_layout.addLayout(left, 3)

        right = QFrame()
        right.setObjectName("heroSide")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(18, 16, 18, 16)
        right_layout.addWidget(QLabel("MODELOS V3"))
        for name, params, color in (
            ("CNN COMPACTA", "51.540 parámetros", "#60A5FA"),
            ("CNN PROFUNDA", "88.204 parámetros", "#34D399"),
        ):
            row = QHBoxLayout()
            dot = QLabel("●")
            dot.setStyleSheet(f"color:{color}; font-size:17px;")
            text = QLabel(f"{name}\n{params}")
            text.setObjectName("heroSideText")
            row.addWidget(dot)
            row.addWidget(text)
            row.addStretch()
            right_layout.addLayout(row)
        hero_layout.addWidget(right, 2)
        root.addWidget(hero)

        root.addWidget(section_title("Estado de los recursos del proyecto"))
        status_grid = QGridLayout()
        status_grid.setSpacing(10)
        status_names = [
            ("patterns", "Patrones EPROM"),
            ("dataset", "Dataset V3"),
            ("metadata", "Metadatos"),
            ("training", "Historial de entrenamiento"),
            ("evaluation", "Evaluación final"),
            ("robustness", "Evaluación de robustez"),
            ("model_compact", "Modelo compacto"),
            ("model_deep", "Modelo profundo"),
        ]
        status = self.data.project_status()
        for index, (key, label_text) in enumerate(status_names):
            item = make_card(object_name="statusCard")
            row = QHBoxLayout(item)
            row.setContentsMargins(14, 11, 14, 11)
            state = status.get(key, False)
            mark = QLabel("●")
            mark.setStyleSheet(
                f"color:{'#16A34A' if state else '#DC6B6B'}; font-size:14px;"
            )
            label = QLabel(label_text)
            label.setObjectName("statusText")
            state_label = QLabel("DISPONIBLE" if state else "NO ENCONTRADO")
            state_label.setObjectName("statusValue")
            row.addWidget(mark)
            row.addWidget(label)
            row.addStretch()
            row.addWidget(state_label)
            status_grid.addWidget(item, index // 2, index % 2)
        root.addLayout(status_grid)
        root.addStretch()
