from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QScrollArea, QComboBox, QTableWidget, QTableWidgetItem, QFrame
)

from ..servicios.datos import ProjectData, PATHS
from .componentes import (
    make_card, metric_card, page_heading, section_title,
    image_label, fill_table
)


class EntrenamientoPage(QWidget):
    def __init__(self):
        super().__init__()
        self.data = ProjectData()
        root_outer = QVBoxLayout(self)
        root_outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        root_outer.addWidget(scroll)

        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(28, 24, 28, 28)
        root.setSpacing(18)
        root.addLayout(page_heading(
            "Arquitecturas y entrenamiento",
            "Resultados registrados durante el entrenamiento offline de las dos CNN V3."
        ))

        training = self.data.training
        results = training.get("resultados", {})
        evaluation = self.data.evaluation.get("resultados_modelos", {})

        cards = QGridLayout()
        cards.setSpacing(12)
        for col, (key, title, color) in enumerate((
            ("compacta", "CNN compacta", "blue"),
            ("profunda", "CNN profunda", "green")
        )):
            r = results.get(key, {})
            model_key = "COMPACTA" if key == "compacta" else "PROFUNDA"
            ev = evaluation.get(model_key, {})
            val_acc = r.get("evaluacion_modelo_guardado_validacion", {}).get("accuracy", 0) * 100
            test_acc = ev.get("accuracy", 0) * 100
            cards.addWidget(metric_card(
                f"{title} · validación", f"{val_acc:.3f}%",
                f"Mejor época: {r.get('mejor_epoca_por_val_loss', '—')}", color
            ), 0, col)
            cards.addWidget(metric_card(
                f"{title} · prueba", f"{test_acc:.3f}%",
                "Evaluación independiente del conjunto de prueba", color
            ), 1, col)
        root.addLayout(cards)

        root.addWidget(section_title("Arquitectura y entrenamiento"))
        models_row = QHBoxLayout()
        architecture_text = {
            "compacta": "Conv2D 16 → Conv2D 16 → MaxPool → Conv2D 32 → Conv2D 32 → Flatten → Dense 64 → Softmax 36",
            "profunda": "Conv2D 24 → Conv2D 24 → MaxPool → Conv2D 48 → Conv2D 48 → Flatten → Dense 64 → Softmax 36",
        }
        for key, title in (("compacta", "CNN COMPACTA"), ("profunda", "CNN PROFUNDA")):
            r = results.get(key, {})
            card = make_card(object_name="panelCard")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(18, 16, 18, 16)
            label = QLabel(title)
            label.setObjectName("sectionTitle")
            layout.addWidget(label)
            lines = [
                f"Modelo: {r.get('nombre_modelo', 'No disponible')}",
                f"Parámetros: {int(r.get('parametros', 0)):,}",
                f"Épocas ejecutadas: {r.get('epocas_ejecutadas', '—')}",
                f"Mejor época: {r.get('mejor_epoca_por_val_loss', '—')}",
                f"Tiempo de entrenamiento: {r.get('tiempo_entrenamiento_segundos', 0):.2f} s",
                f"Loss de validación: {r.get('mejor_val_loss_historial', 0):.6f}",
            ]
            for line in lines:
                item = QLabel(line)
                item.setObjectName("bodyText")
                layout.addWidget(item)
            structure = QLabel("Estructura: " + architecture_text[key])
            structure.setObjectName("architectureText")
            structure.setWordWrap(True)
            layout.addWidget(structure)
            models_row.addWidget(card)
        root.addLayout(models_row)

        root.addWidget(section_title("Curvas de aprendizaje"))
        charts = QHBoxLayout()
        for title, path in (
            ("CNN compacta · accuracy y pérdida", PATHS["curve_compact"]),
            ("CNN profunda · accuracy y pérdida", PATHS["curve_deep"])
        ):
            card = make_card(object_name="panelCard")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(12, 12, 12, 12)
            label = QLabel(title)
            label.setObjectName("sectionTitle")
            layout.addWidget(label)
            layout.addWidget(image_label(path, 290))
            charts.addWidget(card, 1)
        root.addLayout(charts)

        root.addWidget(section_title("Métricas por carácter · conjunto de prueba"))
        metrics_card = make_card(object_name="panelCard")
        metrics_layout = QVBoxLayout(metrics_card)
        metrics_layout.setContentsMargins(15, 13, 15, 15)
        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Arquitectura:"))
        self.metric_selector = QComboBox()
        self.metric_selector.addItem("CNN compacta", "compacta")
        self.metric_selector.addItem("CNN profunda", "profunda")
        self.metric_selector.currentIndexChanged.connect(self.update_class_metrics)
        selector_row.addWidget(self.metric_selector)
        selector_row.addStretch()
        metrics_layout.addLayout(selector_row)
        self.metrics_table = QTableWidget()
        self.metrics_table.setMinimumHeight(330)
        metrics_layout.addWidget(self.metrics_table)
        root.addWidget(metrics_card)

        config = training.get("configuracion", {})
        root.addWidget(section_title("Configuración registrada"))
        config_card = make_card(object_name="noteCard")
        config_layout = QVBoxLayout(config_card)
        config_layout.setContentsMargins(17, 14, 17, 14)
        for text in (
            f"Semilla: {config.get('semilla', '—')}",
            f"Épocas máximas: {config.get('epocas_maximas', '—')} · Batch size: {config.get('batch_size', '—')}",
            f"Learning rate inicial: {config.get('learning_rate_inicial', '—')}",
            f"Early stopping: paciencia {config.get('early_stopping_patience', '—')}",
            f"Balanceo: {config.get('balanceo', '—')}",
            f"Entrada: {config.get('entrada', '—')}",
            "El conjunto de prueba no se utilizó durante el entrenamiento."
        ):
            label = QLabel(text)
            label.setObjectName("bodyText")
            label.setWordWrap(True)
            config_layout.addWidget(label)
        root.addWidget(config_card)
        root.addStretch()
        scroll.setWidget(content)
        self.update_class_metrics(0)

    def update_class_metrics(self, _index):
        model = self.metric_selector.currentData()
        rows = self.data.class_metrics(model)
        formatted = []
        for row in rows:
            try:
                formatted.append([
                    row.get("clase", ""),
                    f"{float(row.get('precision', 0))*100:.2f}%",
                    f"{float(row.get('recall', 0))*100:.2f}%",
                    f"{float(row.get('f1', 0))*100:.2f}%",
                    row.get("soporte", ""),
                ])
            except (TypeError, ValueError):
                continue
        fill_table(
            self.metrics_table,
            ["Carácter", "Precisión", "Recall", "F1-score", "Soporte"],
            formatted
        )
