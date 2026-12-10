from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QScrollArea, QComboBox, QTableWidget, QFrame, QTabWidget, QPushButton, QProgressBar, QStackedWidget
)

from ..servicios.datos import ProjectData, PATHS
from .aprendizaje_visual import DemoCNN, RegistrosVisuales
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


class EmulatorTrainingTab(QWidget):
    """Resultados registrados del entrenamiento y la prueba final B3.4."""

    def __init__(self, data: ProjectData):
        super().__init__()
        self.data = data
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 16, 14, 18)
        root.setSpacing(13)

        training_summary = data.emulator_training
        evaluation_summary = data.emulator_evaluation
        metrics_test = evaluation_summary.get("metricas", {})
        selected = training_summary.get("seleccion_preliminar", {}).get("variante", "sin_pesos")
        training_result = training_summary.get("resultados", {}).get(selected, {})
        metrics_val = training_result.get("metricas_validacion", {})

        banner = make_card(object_name="integrityCard")
        banner_layout = QHBoxLayout(banner)
        banner_layout.setContentsMargins(14, 10, 14, 10)
        mark = QLabel("●")
        mark.setObjectName("integrityMark")
        note = QLabel(
            "CNN EMULADORA V1 · MODELO ENTRENADO OFFLINE · EVALUACIÓN B3.4 COMPLETADA. "
            "Esta pestaña consulta los registros existentes; no inicia entrenamiento ni modifica pesos."
        )
        note.setObjectName("integrityText")
        note.setWordWrap(True)
        banner_layout.addWidget(mark)
        banner_layout.addWidget(note, 1)
        root.addWidget(banner)

        training_stats = QGridLayout()
        training_stats.setSpacing(9)
        training_stats.addWidget(metric_card(
            "Variante seleccionada", selected.replace("_", " ").upper(),
            "Selección basada en métricas de validación", "blue"
        ), 0, 0)
        training_stats.addWidget(metric_card(
            "Épocas ejecutadas", str(training_result.get("epocas_ejecutadas", "—")),
            "Entrenamiento con early stopping", "cyan"
        ), 0, 1)
        best_loss = training_result.get("mejor_val_loss")
        training_stats.addWidget(metric_card(
            "Mejor validation loss", f"{float(best_loss):.5f}" if best_loss is not None else "—",
            "Menor pérdida registrada durante validación", "green"
        ), 0, 2)
        train_time = training_result.get("tiempo_entrenamiento_segundos")
        training_stats.addWidget(metric_card(
            "Tiempo de entrenamiento", f"{float(train_time):.2f} s" if train_time is not None else "—",
            "Tiempo del entrenamiento original", "blue"
        ), 0, 3)
        root.addLayout(training_stats)

        root.addWidget(section_title("Resultados de validación y prueba"))
        test_stats = QGridLayout()
        test_stats.setSpacing(9)
        test_cards = [
            ("Accuracy de validación", metrics_val.get("accuracy"), "Validación · supervisión y selección", "cyan"),
            ("Macro F1 de validación", metrics_val.get("macro_f1"), "Promedio equilibrado entre clases", "blue"),
            ("Accuracy de prueba", metrics_test.get("accuracy"), "15.000 muestras reservadas", "green"),
            ("Macro F1 de prueba", metrics_test.get("macro_f1"), "Rendimiento medio entre las 36 clases", "blue"),
            ("Balanced accuracy", metrics_test.get("balanced_accuracy"), "Promedio del recall de las clases", "cyan"),
            ("Weighted F1", metrics_test.get("weighted_f1"), "F1 ponderado por soporte", "blue"),
            ("Accuracy con empate", metrics_test.get("accuracy_con_empate"), f"{int(metrics_test.get('muestras_con_empate', 0)):,} muestras", "cyan"),
            ("Accuracy sin empate", metrics_test.get("accuracy_sin_empate"), f"{int(metrics_test.get('muestras_sin_empate', 0)):,} muestras", "green"),
        ]
        for index, (title, value, caption, accent) in enumerate(test_cards):
            value_text = f"{float(value) * 100:.2f}%" if value is not None else "—"
            test_stats.addWidget(metric_card(title, value_text, caption, accent), index // 4, index % 4)
        root.addLayout(test_stats)

        extra = make_card(object_name="noteCard")
        extra_layout = QGridLayout(extra)
        extra_layout.setContentsMargins(14, 11, 14, 11)
        extra_layout.setSpacing(8)
        extra_items = [
            ("Muestras de prueba", f"{int(metrics_test.get('muestras_prueba', 0)):,}"),
            ("Predicciones incorrectas", f"{int(metrics_test.get('errores_totales', 0)):,}"),
            ("Confianza Softmax media", f"{float(metrics_test.get('confianza_media', 0))*100:.2f}%" if metrics_test else "—"),
            ("Tiempo de evaluación", f"{float(metrics_test.get('tiempo_evaluacion_segundos', 0)):.2f} s" if metrics_test else "—"),
        ]
        for index, (key, value) in enumerate(extra_items):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(3)
            key_label = QLabel(key.upper())
            key_label.setObjectName("metricTitle")
            value_label = QLabel(value)
            value_label.setObjectName("definitionTerm")
            cell_layout.addWidget(key_label)
            cell_layout.addWidget(value_label)
            extra_layout.addWidget(cell, 0, index)
        root.addWidget(extra)

        architecture = make_card(object_name="noteCard")
        architecture_layout = QVBoxLayout(architecture)
        architecture_layout.setContentsMargins(15, 12, 15, 12)
        architecture_layout.addWidget(section_title("Arquitectura de la CNN emuladora"))
        architecture_text = QLabel(
            "Entrada 8×8×1 → Conv2D 32 + Batch Normalization → Conv2D 32 → "
            "MaxPooling 2×2 → Dropout 0,15 → Conv2D 64 + Batch Normalization → "
            "Flatten → Dense 96 → Dropout 0,30 → Softmax 36 clases."
        )
        architecture_text.setObjectName("architectureText")
        architecture_text.setWordWrap(True)
        architecture_layout.addWidget(architecture_text)
        root.addWidget(architecture)

        config = training_summary.get("configuracion", {})
        root.addWidget(section_title("Configuración registrada"))
        config_card = make_card(object_name="panelCard")
        config_layout = QGridLayout(config_card)
        config_layout.setContentsMargins(14, 12, 14, 12)
        config_layout.setSpacing(8)
        config_items = [
            ("Semilla", config.get("semilla", "—")),
            ("Épocas máximas", config.get("epocas_maximas", "—")),
            ("Batch size", config.get("batch_size", "—")),
            ("Learning rate", config.get("learning_rate_inicial", "—")),
            ("Optimizador", config.get("optimizador", "—")),
            ("Función de pérdida", config.get("perdida", "—")),
            ("Entrada", config.get("entrada", "—")),
            ("Ponderación", "Sin pesos de clase" if selected == "sin_pesos" else "Con pesos de clase"),
        ]
        for index, (key, value) in enumerate(config_items):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(3)
            key_label = QLabel(str(key).upper())
            key_label.setObjectName("metricTitle")
            value_label = QLabel(str(value))
            value_label.setObjectName("bodyText")
            value_label.setWordWrap(True)
            cell_layout.addWidget(key_label)
            cell_layout.addWidget(value_label)
            config_layout.addWidget(cell, index // 4, index % 4)
        root.addWidget(config_card)

        root.addWidget(section_title("Curvas de aprendizaje"))
        curve_card = make_card(object_name="panelCard")
        curve_layout = QVBoxLayout(curve_card)
        curve_layout.setContentsMargins(12, 11, 12, 11)
        curve_description = QLabel(
            "Evolución del accuracy y de la pérdida durante el entrenamiento y la validación."
        )
        curve_description.setObjectName("bodyText")
        curve_layout.addWidget(curve_description)
        curve_layout.addWidget(image_label(PATHS["emulator_curve"], max_height=390, min_height=230))
        root.addWidget(curve_card)

        root.addWidget(section_title("Matriz de confusión · conjunto de prueba"))
        confusion_tabs = QTabWidget()
        confusion_tabs.setObjectName("modelTabs")
        confusion_tabs.addTab(
            image_label(PATHS["emulator_confusion"], max_height=680, min_height=500),
            "Valores absolutos"
        )
        confusion_tabs.addTab(
            image_label(PATHS["emulator_confusion_normalized"], max_height=680, min_height=500),
            "Normalizada"
        )
        root.addWidget(confusion_tabs)

        root.addWidget(section_title("Métricas por carácter · prueba"))
        report = evaluation_summary.get("reporte_por_clase", {})
        rows = []
        for item in data.emulator_classes:
            character = str(item.get("caracter", ""))
            class_id = int(item.get("etiqueta", -1))
            row = report.get(character, report.get(str(class_id), {}))
            if not row:
                continue
            rows.append([
                character,
                str(class_id),
                f"{float(row.get('precision', 0))*100:.2f}%",
                f"{float(row.get('recall', 0))*100:.2f}%",
                f"{float(row.get('f1-score', 0))*100:.2f}%",
                str(int(row.get("support", 0))),
                f"0x{int(item.get('direccion_real', 0)):03X}",
            ])
        table_card = make_card(object_name="panelCard")
        table_layout = QVBoxLayout(table_card)
        table_layout.setContentsMargins(12, 11, 12, 11)
        table = QTableWidget()
        fill_table(table, ["Carácter", "Clase", "Precision", "Recall", "F1-score", "Soporte", "Dirección"], rows)
        table.setMinimumHeight(470)
        table_layout.addWidget(table)
        root.addWidget(table_card)

        methodology = make_card(object_name="warningCard")
        methodology_layout = QVBoxLayout(methodology)
        methodology_layout.setContentsMargins(15, 12, 15, 12)
        methodology_layout.addWidget(section_title("Alcance de la evaluación"))
        methodology_text = QLabel(
            "La CNN emuladora aprende a aproximar la dirección elegida por el comparador "
            "matemático de patrones. El conjunto de prueba contiene 15.000 matrices y no se "
            "utilizó para entrenar ni seleccionar el modelo. El 83,64% corresponde a la "
            "coincidencia de la clase/dirección EPROM en ese conjunto reservado. Los datos "
            "de entrenamiento fueron generados sintéticamente por software; no son capturas "
            "ni mediciones del hardware físico."
        )
        methodology_text.setObjectName("bodyText")
        methodology_text.setWordWrap(True)
        methodology_layout.addWidget(methodology_text)
        root.addWidget(methodology)
        root.addStretch()


class EntrenamientoTecnico(QWidget):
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
            "Consulta de los resultados de entrenamiento y evaluación offline de las tres CNN. Esta pestaña no permite entrenar ni modificar modelos."
        ))

        read_only = make_card(object_name="integrityCard")
        read_layout = QHBoxLayout(read_only)
        read_layout.setContentsMargins(15, 11, 15, 11)
        mark = QLabel("●")
        mark.setObjectName("integrityMark")
        text = QLabel(
            "CONSULTA DE SOLO LECTURA · Las CNN compacta y profunda V3 permanecen intactas. "
            "La emuladora también se carga sin entrenamiento: métricas, curvas y matrices "
            "se consultan desde los archivos de resultados existentes."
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

        root.addWidget(section_title("Tercera CNN · emuladora · B3.4"))
        root.addWidget(EmulatorTrainingTab(self.data))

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


class EntrenamientoPage(QWidget):
    """Resumen de exposición; los registros originales siguen disponibles."""
    def __init__(self):
        super().__init__()
        self.data = ProjectData()
        self.setStyleSheet("""
            QWidget#learningHome {background:#091323;}
            QWidget#learningHome QLabel {color:#B6C9DF;background:transparent;}
            QFrame#learningPanel {background:#13243B;border:1px solid #36516D;border-radius:12px;}
            QWidget#learningHome QPushButton {background:#1769AA;color:white;border:0;border-radius:8px;padding:10px;font-weight:700;}
            QWidget#learningHome QPushButton:hover {background:#2488CC;}
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        stack = QStackedWidget()
        outer.addWidget(stack)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        stack.addWidget(scroll)
        home = QWidget()
        home.setObjectName("learningHome")
        scroll.setWidget(home)
        root = QVBoxLayout(home)
        root.setContentsMargins(28,20,28,24)
        root.setSpacing(12)
        def label(s, size=14, color="#B6C9DF", bold=False):
            w = QLabel(s)
            w.setWordWrap(True)
            w.setStyleSheet(f"color:{color};font-size:{size}px;font-weight:{700 if bold else 400};")
            return w
        def panel():
            frame = QFrame()
            frame.setObjectName("learningPanel")
            lay = QVBoxLayout(frame)
            lay.setContentsMargins(14,12,14,12)
            return frame, lay
        root.addWidget(label("03 / APRENDIZAJE AUTOMÁTICO",13,"#38BDF8",True))
        root.addWidget(label("¿Cómo aprende una inteligencia artificial?",30,"#F8FAFC",True))
        root.addWidget(label("Las redes aprenden de ejemplos antes de reconocer una entrada nueva.",16))
        demo, demo_layout = panel()
        demo_layout.addWidget(label("Dentro de una CNN · experimenta con los filtros",20,"#F8FAFC",True))
        demo_layout.addWidget(DemoCNN())
        demo_layout.addWidget(label("Convolución: busca rasgos. ReLU: conserva respuestas positivas. MaxPooling: reduce dimensiones. Flatten y Dense: combinan rasgos. Softmax: distribuye probabilidades entre 36 clases.",14))
        root.addWidget(demo)
        steps = QHBoxLayout()
        for number, title, desc in (
            ("01","Ejemplos","Matrices binarias y etiquetas."),
            ("02","Convolución","Detecta rasgos y formas."),
            ("03","Aprendizaje","Ajusta pesos para reducir el error."),
            ("04","Evaluación","Comprueba resultados con datos reservados.")):
            frame, lay = panel()
            lay.addWidget(label(number,25,"#38BDF8",True))
            lay.addWidget(label(title,17,"#F8FAFC",True))
            lay.addWidget(label(desc))
            steps.addWidget(frame,1)
        root.addLayout(steps)
        root.addWidget(label("Resultados reales · conjuntos de prueba",20,"#F8FAFC",True))
        cards = QHBoxLayout()
        for key, name, color in (("COMPACTA","CNN compacta","#60A5FA"),("PROFUNDA","CNN profunda","#2DD4BF"),("EMULADORA","CNN emuladora","#A78BFA")):
            frame, lay = panel()
            if key == "EMULADORA":
                value = self.data.emulator_evaluation.get("metricas",{}).get("accuracy")
                desc = "Coincidencia con el comparador matemático · 15.000 matrices sintéticas"
            else:
                value = self.data.evaluation.get("resultados_modelos",{}).get(key,{}).get("accuracy")
                desc = "Reconocimiento de caracteres · conjunto de prueba V3"
            lay.addWidget(label(name,18,color,True))
            lay.addWidget(label("—" if value is None else f"{float(value):.2%}",34,color,True))
            bar = QProgressBar()
            bar.setRange(0,10000)
            bar.setValue(0 if value is None else round(float(value)*10000))
            bar.setTextVisible(False)
            bar.setFixedHeight(9)
            bar.setStyleSheet(f"QProgressBar {{background:#263A54;border:0;border-radius:4px;}} QProgressBar::chunk {{background:{color};border-radius:4px;}}")
            lay.addWidget(bar)
            lay.addWidget(label(desc,13))
            cards.addWidget(frame,1)
        root.addLayout(cards)
        root.addWidget(label("Las métricas de reconocimiento y emulación corresponden a objetivos y conjuntos distintos; no son una comparación directa. No son mediciones del circuito físico.",13))
        frame, lay = panel()
        lay.addWidget(label("Explora el aprendizaje y la evaluación reales",20,"#F8FAFC",True))
        lay.addWidget(label("Selecciona una CNN y desplaza la época para recorrer su historial. La matriz inferior muestra la evaluación final, no la época seleccionada.",14))
        lay.addWidget(RegistrosVisuales())
        root.addWidget(frame)
        detail = QPushButton("Consultar arquitectura, matrices de confusión y métricas completas")
        root.addWidget(detail)
        technical = QWidget()
        tech_layout = QVBoxLayout(technical)
        back = QPushButton("← Volver al modo feria")
        tech_layout.addWidget(back)
        tech_layout.addWidget(EntrenamientoTecnico(),1)
        stack.addWidget(technical)
        detail.clicked.connect(lambda: stack.setCurrentIndex(1))
        back.clicked.connect(lambda: stack.setCurrentIndex(0))
