from __future__ import annotations

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QLinearGradient, QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout, QFrame,
    QScrollArea, QSizePolicy
)

from ..servicios.datos import ProjectData
from .componentes import make_card, metric_card, page_heading, section_title


class MatrixHeroVisual(QWidget):
    """Ilustración vectorial de la ruta matriz 8x8 -> CNN -> EPROM."""

    def __init__(self, matrix=None, parent=None):
        super().__init__(parent)
        self.matrix = matrix
        self.setMinimumSize(330, 218)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect().adjusted(2, 2, -2, -2)

        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0.0, QColor("#203B5A"))
        gradient.setColorAt(1.0, QColor("#101D31"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(gradient))
        painter.drawRoundedRect(QRectF(rect), 17, 17)

        width = rect.width()
        height = rect.height()
        cell = max(10, min(15, int((height - 82) / 8), int((width - 255) / 8)))
        matrix_w = cell * 8
        matrix_x = rect.left() + 22
        matrix_y = rect.top() + 47

        painter.setPen(QColor("#B8CBE0"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(QRectF(matrix_x, rect.top() + 17, matrix_w + 12, 18),
                         Qt.AlignmentFlag.AlignLeft, "ENTRADA BINARIA")

        source = self.matrix
        if source is None:
            source = [[0, 1, 1, 1, 1, 0, 0, 0],
                      [0, 1, 0, 0, 0, 1, 0, 0],
                      [0, 1, 0, 0, 0, 1, 0, 0],
                      [0, 1, 1, 1, 1, 0, 0, 0],
                      [0, 1, 0, 0, 0, 1, 0, 0],
                      [0, 1, 0, 0, 0, 1, 0, 0],
                      [0, 1, 0, 0, 0, 1, 0, 0],
                      [0, 0, 0, 0, 0, 0, 0, 0]]

        for row in range(8):
            for col in range(8):
                value = int(source[row][col])
                x = matrix_x + col * cell
                y = matrix_y + row * cell
                color = QColor("#57C8F2") if value else QColor("#35506D")
                painter.setBrush(color)
                painter.setPen(QPen(QColor("#7DA4C7"), 0.55))
                painter.drawRoundedRect(QRectF(x, y, cell - 2, cell - 2), 2, 2)

        painter.setPen(QColor("#9DB4CC"))
        painter.setFont(QFont("Segoe UI", 8))
        painter.drawText(QRectF(matrix_x, matrix_y + matrix_w + 5, matrix_w + 8, 18),
                         Qt.AlignmentFlag.AlignCenter, "8 × 8  ·  64 bits")

        # Flecha de entrada a la red.
        arrow_y = matrix_y + matrix_w / 2
        network_left = matrix_x + matrix_w + 28
        network_right = min(rect.right() - 105, network_left + max(90, width * 0.30))
        painter.setPen(QPen(QColor("#6FC8EA"), 2))
        painter.drawLine(QPointF(matrix_x + matrix_w + 8, arrow_y), QPointF(network_left - 9, arrow_y))
        painter.drawLine(QPointF(network_left - 14, arrow_y - 5), QPointF(network_left - 9, arrow_y))
        painter.drawLine(QPointF(network_left - 14, arrow_y + 5), QPointF(network_left - 9, arrow_y))

        # Tres capas de neuronas conectadas.
        layer_x = [network_left + 8, (network_left + network_right) / 2, network_right - 8]
        layer_counts = [4, 5, 3]
        layer_points = []
        for x, count in zip(layer_x, layer_counts):
            ys = [matrix_y + 10 + i * (matrix_w - 20) / max(1, count - 1) for i in range(count)]
            layer_points.append([QPointF(x, y) for y in ys])
        painter.setPen(QPen(QColor("#547A9D"), 0.8))
        for first, second in zip(layer_points[:-1], layer_points[1:]):
            for p1 in first:
                for p2 in second:
                    painter.drawLine(p1, p2)
        for layer_index, points in enumerate(layer_points):
            node_color = QColor("#54C7EF") if layer_index == 0 else QColor("#5EE0B2")
            painter.setPen(QPen(QColor("#D5E9F7"), 0.8))
            painter.setBrush(node_color)
            for point in points:
                painter.drawEllipse(point, 5.0, 5.0)

        painter.setPen(QColor("#D3E4F5"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        painter.drawText(QRectF(network_left - 4, matrix_y + matrix_w + 5,
                                max(95, network_right - network_left + 8), 18),
                         Qt.AlignmentFlag.AlignCenter, "CNN · 36 clases")

        # Flecha y bloque EPROM.
        chip_x = rect.right() - 91
        chip_y = matrix_y + matrix_w / 2 - 28
        painter.setPen(QPen(QColor("#6FC8EA"), 2))
        painter.drawLine(QPointF(network_right + 10, arrow_y), QPointF(chip_x - 10, arrow_y))
        painter.drawLine(QPointF(chip_x - 15, arrow_y - 5), QPointF(chip_x - 10, arrow_y))
        painter.drawLine(QPointF(chip_x - 15, arrow_y + 5), QPointF(chip_x - 10, arrow_y))
        painter.setBrush(QColor("#27496A"))
        painter.setPen(QPen(QColor("#5E91B7"), 1.2))
        painter.drawRoundedRect(QRectF(chip_x, chip_y, 70, 56), 8, 8)
        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        painter.drawText(QRectF(chip_x, chip_y + 8, 70, 18), Qt.AlignmentFlag.AlignCenter, "EPROM")
        painter.setPen(QColor("#A9C6DD"))
        painter.setFont(QFont("Consolas", 8))
        painter.drawText(QRectF(chip_x, chip_y + 28, 70, 16), Qt.AlignmentFlag.AlignCenter, "0x000–118")


GLOSSARY = [
    ("Red neuronal convolucional (CNN)", "Red neuronal diseñada para reconocer patrones espaciales. En este proyecto procesa matrices binarias de 8×8."),
    ("Convolución", "Operación que desplaza un filtro sobre la matriz para detectar características locales, como bordes y segmentos."),
    ("Filtro o kernel", "Pequeña matriz de pesos aprendibles que se aplica a la entrada durante la convolución."),
    ("Mapa de características", "Resultado de aplicar un filtro; resalta dónde aparecen determinadas características en la entrada."),
    ("MaxPooling 2×2", "Reduce el tamaño espacial conservando el valor máximo de cada región de 2×2."),
    ("Flatten", "Convierte los mapas de características en un vector para entregarlo a las capas densas."),
    ("Capa Dense", "Capa completamente conectada que combina las características aprendidas para realizar la clasificación."),
    ("Softmax", "Convierte las salidas finales en puntuaciones normalizadas para las 36 clases."),
    ("Dropout", "Durante el entrenamiento desactiva aleatoriamente algunas neuronas para reducir la dependencia excesiva entre ellas."),
    ("Parámetros", "Pesos y sesgos que la red aprende durante el entrenamiento. No son las muestras del dataset."),
    ("Época", "Una pasada completa por todas las muestras del conjunto de entrenamiento."),
    ("Batch size", "Cantidad de muestras procesadas en cada lote antes de actualizar los pesos."),
    ("Learning rate", "Tamaño de los pasos que utiliza el optimizador al ajustar los parámetros de la red."),
    ("Optimizador Adam", "Algoritmo que actualiza los pesos de la red usando estimaciones adaptativas del gradiente."),
    ("Loss o pérdida", "Valor de la función que cuantifica el error del modelo. Durante el entrenamiento se busca reducirlo."),
    ("Pérdida sparse categorical crossentropy", "Función de pérdida utilizada para clasificar entre varias clases cuando las etiquetas son enteros."),
    ("Validation loss", "Pérdida calculada con el conjunto de validación, que no se utiliza para actualizar los pesos."),
    ("Early stopping", "Mecanismo que detiene el entrenamiento cuando la métrica supervisada deja de mejorar durante varias épocas."),
    ("Class weight", "Ponderación aplicada durante el entrenamiento para compensar diferencias en la cantidad de muestras por clase."),
    ("Accuracy", "Proporción total de predicciones correctas respecto al número de muestras evaluadas."),
    ("Precision", "De las muestras predichas como una clase, qué proporción pertenece realmente a esa clase."),
    ("Recall", "De las muestras que realmente pertenecen a una clase, qué proporción logró detectar el modelo."),
    ("F1-score", "Media armónica entre precision y recall; resume el equilibrio entre ambas métricas."),
    ("Macro F1", "Promedio del F1-score de las clases, dando el mismo peso a cada clase evaluada."),
    ("Soporte (support)", "Cantidad de muestras reales de una clase que se utilizaron para calcular sus métricas."),
    ("Matriz de confusión", "Tabla que compara clases reales y predichas para identificar aciertos y confusiones entre caracteres."),
    ("Entrenamiento", "Conjunto de datos utilizado para que la red aprenda sus parámetros."),
    ("Validación", "Conjunto independiente utilizado para supervisar el entrenamiento y seleccionar el mejor modelo."),
    ("Prueba", "Conjunto reservado para medir el rendimiento final. No debe utilizarse para entrenar el modelo."),
    ("Metadatos", "Información que documenta origen, dimensiones, criterios de generación, distribución y depuración del dataset."),
    ("Inferencia", "Uso de un modelo ya entrenado para producir una predicción a partir de una nueva matriz."),
    ("Confianza de salida", "Puntuación Softmax asociada a una clase. No garantiza por sí sola que la predicción sea correcta ni que esté calibrada."),
    ("Top 3", "Las tres clases que obtuvieron las puntuaciones Softmax más altas para una entrada."),
    ("Etiqueta de clase", "Número de 0 a 35 que identifica cada carácter dentro del conjunto de 36 clases."),
    ("Dirección EPROM", "Dirección de memoria asociada al patrón. En este proyecto las direcciones reales avanzan de 8 en 8."),
    ("Sobreajuste (overfitting)", "Situación en la que el modelo aprende demasiado los ejemplos de entrenamiento y pierde capacidad de generalizar."),
    ("Generalización", "Capacidad del modelo para reconocer correctamente matrices nuevas que no utilizó durante el entrenamiento."),
    ("Robustez", "Capacidad de conservar el reconocimiento cuando la matriz presenta modificaciones controladas."),
    ("Distancia de Hamming", "Número de posiciones diferentes entre dos matrices binarias de 8×8. Se calcula comparando sus 64 bits."),
    ("Empate del comparador", "Ocurre cuando dos o más patrones EPROM comparten la misma distancia mínima respecto a la matriz de entrada."),
    ("Criterio de desempate", "Cuando varias direcciones alcanzan la distancia mínima, el simulador selecciona la menor dirección física EPROM."),
    ("Dataset sintético", "Conjunto de matrices generadas por software. En la emuladora, cada matriz aleatoria recibe una etiqueta calculada por el simulador."),
    ("CNN emuladora", "Tercera red entrenada para aproximar la clase y dirección EPROM seleccionadas por el comparador matemático."),
    ("Balanced accuracy", "Promedio del recall de las clases; permite observar el rendimiento sin que las clases numerosas dominen la métrica."),
]


class InicioPage(QWidget):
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
        root.setSpacing(18)
        root.addLayout(page_heading(
            "Sistema de reconocimiento de caracteres",
            "Matriz binaria 8×8 · 36 clases · dos CNN de reconocimiento y una CNN emuladora en modo de inferencia."
        ))

        evaluation = self.data.evaluation.get("resultados_modelos", {})
        compact = evaluation.get("COMPACTA", {})
        deep = evaluation.get("PROFUNDA", {})
        emulator_metrics = self.data.emulator_evaluation.get("metricas", {})
        emulator_accuracy = emulator_metrics.get("accuracy")
        emulator_accuracy_text = (
            f"{float(emulator_accuracy) * 100:.2f}%" if emulator_accuracy is not None else "—"
        )
        meta = self.data.metadata
        total = int(meta.get("total_muestras_unicas", 6561))

        cards = QGridLayout()
        cards.setSpacing(12)
        cards.addWidget(metric_card(
            "Clases reconocibles", str(meta.get("numero_clases", 36)),
            "Dígitos 0–9 y letras A–Z", "blue"
        ), 0, 0)
        cards.addWidget(metric_card(
            "Entrada", "8 × 8", "64 bits binarios · orden MSB primero", "cyan"
        ), 0, 1)
        cards.addWidget(metric_card(
            "CNN compacta", f"{compact.get('accuracy', 0)*100:.2f}%",
            "Accuracy · conjunto de prueba", "blue"
        ), 0, 2)
        cards.addWidget(metric_card(
            "CNN profunda", f"{deep.get('accuracy', 0)*100:.2f}%",
            "Accuracy · prueba V3", "green"
        ), 0, 3)
        cards.addWidget(metric_card(
            "CNN emuladora", emulator_accuracy_text,
            "Accuracy · prueba B3.4", "cyan"
        ), 0, 4)
        root.addLayout(cards)

        hero = make_card(object_name="heroCard")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(22, 20, 22, 20)
        hero_layout.setSpacing(18)
        text_col = QVBoxLayout()
        eyebrow = QLabel("CNN EPROM SYSTEM · V3")
        eyebrow.setObjectName("eyebrow")
        headline = QLabel("Una matriz.\nTres redes.\nUna dirección EPROM." )
        headline.setObjectName("heroTitle")
        headline.setWordWrap(True)
        description = QLabel(
            "El sistema recibe 64 bits y ejecuta tres predicciones: dos CNN V3 reconocen "
            "el carácter y la tercera CNN aproxima la dirección elegida por el comparador. "
            "Los tres modelos se cargan únicamente para inferencia; la interfaz no entrena "
            "ni modifica sus pesos."
        )
        description.setObjectName("heroDescription")
        description.setWordWrap(True)
        text_col.addWidget(eyebrow)
        text_col.addWidget(headline)
        text_col.addWidget(description)
        text_col.addStretch()
        hero_layout.addLayout(text_col, 3)
        matrix = self.data.class_by_char.get("A", {}).get("matriz")
        hero_layout.addWidget(MatrixHeroVisual(matrix), 4)
        root.addWidget(hero)

        root.addWidget(section_title("Datos principales del proyecto"))
        split = QGridLayout()
        split.setSpacing(12)
        train = int(meta.get("muestras_entrenamiento", 4575))
        val = int(meta.get("muestras_validacion", 966))
        test = int(meta.get("muestras_prueba", 1020))
        for col, (title, value, caption, accent) in enumerate((
            ("Dataset compartido V3", f"{total:,}", "Matrices únicas depuradas", "blue"),
            ("Entrenamiento", f"{train:,}", f"{train/total*100:.2f}% del total", "blue"),
            ("Validación", f"{val:,}", f"{val/total*100:.2f}% del total", "cyan"),
            ("Prueba", f"{test:,}", f"{test/total*100:.2f}% del total", "green"),
        )):
            split.addWidget(metric_card(title, value, caption, accent), 0, col)
        root.addLayout(split)

        integrity = make_card(object_name="integrityCard")
        integrity_layout = QHBoxLayout(integrity)
        integrity_layout.setContentsMargins(16, 13, 16, 13)
        integrity_mark = QLabel("●")
        integrity_mark.setObjectName("integrityMark")
        integrity_text = QLabel(
            "MODELOS EN SOLO LECTURA  ·  Las CNN compacta y profunda V3 permanecen protegidas. "
            "La emuladora B3.4 también se carga sin entrenamiento ni modificación de pesos."
        )
        integrity_text.setObjectName("integrityText")
        integrity_text.setWordWrap(True)
        integrity_layout.addWidget(integrity_mark)
        integrity_layout.addWidget(integrity_text, 1)
        root.addWidget(integrity)

        root.addWidget(section_title("Módulos del sistema"))
        modules = QGridLayout()
        modules.setSpacing(11)
        module_specs = [
            ("Reconocimiento", "CNN compacta y profunda V3. Reciben la misma matriz y predicen el carácter y su dirección EPROM.", "DISPONIBLE", "blue"),
            ("Emulación", f"CNN emuladora V1 entrenada offline con matrices sintéticas. Accuracy de prueba: {emulator_accuracy_text}.", "DISPONIBLE · B3.4", "cyan"),
            ("Cámara y hardware", "Módulo reservado para la matriz 8×8 procedente de cámara y la respuesta del comparador físico.", "INTEGRACIÓN PENDIENTE", "green"),
        ]
        for index, (name, description, state, accent) in enumerate(module_specs):
            card = make_card(object_name="glossaryCard")
            layout = QVBoxLayout(card)
            layout.setContentsMargins(14, 12, 14, 12)
            title_label = QLabel(name)
            title_label.setObjectName("definitionTerm")
            detail_label = QLabel(description)
            detail_label.setObjectName("definitionText")
            detail_label.setWordWrap(True)
            state_label = QLabel(state)
            state_label.setObjectName("smallPill")
            layout.addWidget(title_label)
            layout.addWidget(detail_label)
            layout.addWidget(state_label, alignment=Qt.AlignmentFlag.AlignLeft)
            modules.addWidget(card, 0, index)
        root.addLayout(modules)

        root.addWidget(section_title("Glosario técnico del proyecto"))
        glossary_intro = QLabel(
            "Definiciones de los conceptos que aparecen en las pestañas de reconocimiento, "
            "entrenamiento, datos y robustez."
        )
        glossary_intro.setObjectName("bodyText")
        glossary_intro.setWordWrap(True)
        root.addWidget(glossary_intro)

        groups = [
            ("01 · Redes convolucionales", GLOSSARY[:9]),
            ("02 · Entrenamiento", GLOSSARY[9:19]),
            ("03 · Evaluación y datos", GLOSSARY[19:]),
        ]
        for group_title, definitions in groups:
            root.addWidget(section_title(group_title))
            grid = QGridLayout()
            grid.setSpacing(10)
            for index, (term, definition) in enumerate(definitions):
                card = make_card(object_name="glossaryCard")
                layout = QVBoxLayout(card)
                layout.setContentsMargins(13, 11, 13, 11)
                layout.setSpacing(5)
                term_label = QLabel(term)
                term_label.setObjectName("definitionTerm")
                term_label.setWordWrap(True)
                desc_label = QLabel(definition)
                desc_label.setObjectName("definitionText")
                desc_label.setWordWrap(True)
                layout.addWidget(term_label)
                layout.addWidget(desc_label)
                grid.addWidget(card, index // 2, index % 2)
            root.addLayout(grid)

        root.addWidget(section_title("Estado de los recursos del proyecto"))
        status_grid = QGridLayout()
        status_grid.setSpacing(9)
        status_names = [
            ("patterns", "Patrones originales EPROM"),
            ("dataset", "Dataset compartido V3"),
            ("metadata", "Metadatos del dataset"),
            ("training", "Historial de entrenamiento"),
            ("evaluation", "Evaluación final"),
            ("robustness", "Evaluación de robustez"),
            ("model_compact", "Modelo compacto protegido"),
            ("model_deep", "Modelo profundo protegido"),
            ("confusion_compact", "Matriz de confusión compacta"),
            ("confusion_deep", "Matriz de confusión profunda"),
            ("emulator_model", "Modelo CNN emuladora"),
            ("emulator_dataset", "Dataset dividido de la emuladora"),
            ("emulator_mapping", "Mapa de las 36 clases EPROM"),
            ("emulator_training", "Resumen de entrenamiento emuladora"),
            ("emulator_evaluation", "Evaluación final B3.4"),
            ("emulator_curve", "Curvas de la emuladora"),
            ("emulator_confusion", "Matriz de confusión emuladora"),
        ]
        status = self.data.project_status()
        for index, (key, label_text) in enumerate(status_names):
            item = make_card(object_name="statusCard")
            row = QHBoxLayout(item)
            row.setContentsMargins(12, 9, 12, 9)
            state = status.get(key, False)
            mark = QLabel("●")
            mark.setStyleSheet(f"color:{'#16A34A' if state else '#DC6B6B'}; font-size:13px;")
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
        scroll.setWidget(content)
