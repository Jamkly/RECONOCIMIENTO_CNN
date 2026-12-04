from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QScrollArea, QComboBox, QTableWidget, QFrame, QTabWidget
)

from ..servicios.datos import ProjectData, PATHS
from .componentes import (
    make_card, metric_card, page_heading, section_title,
    image_label, fill_table
)


ARCHITECTURES = {
    "compacta": (
        "Entrada 8×8×1 → Conv2D 16 → Conv2D 16 → MaxPooling 2×2 → Dropout 0,10 → "
        "Conv2D 32 → Conv2D 32 → Flatten → Dense 64 → Dropout 0,25 → Softmax 36"
    ),
    "profunda": (
        "Entrada 8×8×1 → Conv2D 24 → Conv2D 24 → MaxPooling 2×2 → Dropout 0,15 → "
        "Conv2D 48 → Conv2D 48 → Flatten → Dense 64 → Dropout 0,30 → Softmax 36"
    ),
}


class ModelTrainingTab(QWidget):
    def __init__(self, data: ProjectData, key: str, title: str):
        super().__init__()
        self.data = data
        self.key = key
        self.model_title = title
        self.model_key = "COMPACTA" if key == "compacta" else "PROFUNDA"

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 16, 14, 18)
        root.setSpacing(14)

        training = data.training.get("resultados", {}).get(key, {})
        evaluation = data.evaluation.get("resultados_modelos", {}).get(self.model_key, {})
        val_result = training.get("evaluacion_modelo_guardado_validacion", {})

        stats = QGridLayout()
        stats.setSpacing(10)
        stats.addWidget(metric_card(
            "Parámetros", f"{int(training.get('parametros', 0)):,}",
            "Pesos y sesgos aprendibles", "blue"
        ), 0, 0)
        stats.addWidget(metric_card(
            "Épocas ejecutadas", str(training.get("epocas_ejecutadas", "—")),
            "Pasadas completas por entrenamiento", "cyan"
        ), 0, 1)
        stats.addWidget(metric_card(
            "Mejor época", str(training.get("mejor_epoca_por_val_loss", "—")),
            "Según la pérdida de validación", "green"
        ), 0, 2)
        stats.addWidget(metric_card(
            "Tiempo de entrenamiento", f"{training.get('tiempo_entrenamiento_segundos', 0):.2f} s",
            "Tiempo registrado durante el entrenamiento original", "blue"
        ), 0, 3)
        root.addLayout(stats)

        metrics = QGridLayout()
        metrics.setSpacing(10)
        metrics.addWidget(metric_card(
            "Accuracy de validación", f"{val_result.get('accuracy', 0)*100:.4f}%",
            "Conjunto de validación", "cyan"
        ), 0, 0)
        metrics.addWidget(metric_card(
            "Loss de validación", f"{val_result.get('loss', 0):.6f}",
            "Modelo guardado · validación", "blue"
        ), 0, 1)
        metrics.addWidget(metric_card(
            "Accuracy de prueba", f"{evaluation.get('accuracy', 0)*100:.4f}%",
            "Conjunto de prueba independiente", "green"
        ), 0, 2)
        metrics.addWidget(metric_card(
            "Loss de prueba", f"{evaluation.get('loss', 0):.6f}",
            "Evaluación final · prueba", "blue"
        ), 0, 3)
        root.addLayout(metrics)

        architecture = make_card(object_name="noteCard")
        architecture_layout = QVBoxLayout(architecture)
        architecture_layout.setContentsMargins(15, 12, 15, 12)
        architecture_layout.addWidget(section_title("Arquitectura registrada"))
        architecture_text = QLabel(ARCHITECTURES[key])
        architecture_text.setObjectName("architectureText")
        architecture_text.setWordWrap(True)
        architecture_layout.addWidget(architecture_text)
        root.addWidget(architecture)

        root.addWidget(section_title("Curvas de aprendizaje"))
        curve_path = PATHS["curve_compact"] if key == "compacta" else PATHS["curve_deep"]
        curve_card = make_card(object_name="panelCard")
        curve_layout = QVBoxLayout(curve_card)
        curve_layout.setContentsMargins(12, 12, 12, 12)
        curve_layout.addWidget(QLabel(
            "Accuracy y loss de entrenamiento y validación por época."
        ))
        curve_layout.addWidget(image_label(curve_path, max_height=370, min_height=230))
        root.addWidget(curve_card)

        root.addWidget(section_title("Matriz de confusión · conjunto de prueba"))
        confusion_path = PATHS["confusion_compact"] if key == "compacta" else PATHS["confusion_deep"]
        confusion_card = make_card(object_name="panelCard")
        confusion_layout = QVBoxLayout(confusion_card)
        confusion_layout.setContentsMargins(12, 12, 12, 12)
        explanation = QLabel(
            "Cada fila representa la clase real y cada columna la clase predicha. "
            "La diagonal principal concentra los aciertos; las celdas fuera de la diagonal "
            "muestran confusiones entre caracteres."
        )
        explanation.setObjectName("bodyText")
        explanation.setWordWrap(True)
        confusion_layout.addWidget(explanation)
        confusion_layout.addWidget(image_label(confusion_path, max_height=620, min_height=500))
        root.addWidget(confusion_card)

        root.addWidget(section_title("Métricas por carácter · conjunto de prueba"))
        table_card = make_card(object_name="panelCard")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 12, 12, 12)
        table = QTableWidget()
        rows = []
        for row in data.class_metrics(key):
            try:
                rows.append([
                    row.get("clase", ""),
                    f"{float(row.get('precision', 0))*100:.2f}%",
                    f"{float(row.get('recall', 0))*100:.2f}%",
                    f"{float(row.get('f1', 0))*100:.2f}%",
                    row.get("soporte", ""),
                ])
            except (TypeError, ValueError):
                continue
        fill_table(table, ["Carácter", "Precision", "Recall", "F1-score", "Soporte"], rows)
        table.setMinimumHeight(420)
        table_layout.addWidget(table)
        root.addWidget(table_card)
        root.addStretch()


class EntrenamientoPage(QWidget):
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
            "Entrenamiento y evaluación",
            "Consulta de los resultados registrados durante el entrenamiento offline de las CNN V3. Esta pestaña no contiene funciones para entrenar ni modificar modelos."
        ))

        read_only = make_card(object_name="integrityCard")
        read_layout = QHBoxLayout(read_only)
        read_layout.setContentsMargins(15, 11, 15, 11)
        mark = QLabel("●")
        mark.setObjectName("integrityMark")
        text = QLabel(
            "CONSULTA DE SOLO LECTURA · Las CNN compacta y profunda se mantienen intactas. "
            "Las métricas, curvas y matrices se cargan desde los archivos de resultados existentes."
        )
        text.setObjectName("integrityText")
        text.setWordWrap(True)
        read_layout.addWidget(mark)
        read_layout.addWidget(text, 1)
        root.addWidget(read_only)

        tabs = QTabWidget()
        tabs.setObjectName("modelTabs")
        tabs.addTab(ModelTrainingTab(self.data, "compacta", "CNN compacta"), "CNN compacta")
        tabs.addTab(ModelTrainingTab(self.data, "profunda", "CNN profunda"), "CNN profunda")
        root.addWidget(tabs)

        emulator = make_card(object_name="pendingCard")
        emulator_layout = QVBoxLayout(emulator)
        emulator_layout.setContentsMargins(16, 13, 16, 13)
        emulator_layout.addWidget(section_title("Tercera CNN · emuladora"))
        pending = QLabel(
            "Pendiente de desarrollo. Cuando se entrene y evalúe con su dataset sintético "
            "documentado, sus parámetros, épocas, curvas, matriz de confusión y métricas "
            "se incorporarán aquí sin alterar los dos modelos V3 actuales."
        )
        pending.setObjectName("bodyText")
        pending.setWordWrap(True)
        emulator_layout.addWidget(pending)
        root.addWidget(emulator)

        config = self.data.training.get("configuracion", {})
        root.addWidget(section_title("Configuración registrada del entrenamiento V3"))
        config_card = make_card(object_name="noteCard")
        config_layout = QGridLayout(config_card)
        config_layout.setContentsMargins(16, 13, 16, 13)
        config_layout.setSpacing(9)
        config_items = [
            ("Semilla", config.get("semilla", "—")),
            ("Épocas máximas", config.get("epocas_maximas", "—")),
            ("Batch size", config.get("batch_size", "—")),
            ("Learning rate inicial", config.get("learning_rate_inicial", "—")),
            ("Early stopping", f"Paciencia {config.get('early_stopping_patience', '—')} épocas"),
            ("Reduce LR", f"Paciencia {config.get('reduce_lr_patience', '—')} épocas"),
            ("Balanceo", config.get("balanceo", "—")),
            ("Formato de entrada", config.get("entrada", "—")),
        ]
        for index, (label_text, value) in enumerate(config_items):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(3)
            key_label = QLabel(label_text.upper())
            key_label.setObjectName("metricTitle")
            value_label = QLabel(str(value))
            value_label.setObjectName("bodyText")
            value_label.setWordWrap(True)
            cell_layout.addWidget(key_label)
            cell_layout.addWidget(value_label)
            config_layout.addWidget(cell, index // 4, index % 4)
        root.addWidget(config_card)

        test_note = QLabel(
            "Nota metodológica: el conjunto de prueba no se utilizó durante el entrenamiento; "
            "se reservó para la evaluación final."
        )
        test_note.setObjectName("hintLabel")
        test_note.setWordWrap(True)
        root.addWidget(test_note)
        root.addStretch()
        scroll.setWidget(content)
