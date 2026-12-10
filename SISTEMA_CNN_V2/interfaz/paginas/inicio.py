from __future__ import annotations

from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QBrush, QLinearGradient, QFont
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout, QFrame,
    QScrollArea, QSizePolicy, QComboBox, QLineEdit, QPushButton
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
        content.setObjectName("technicalContent")
        content.setStyleSheet("""
            QWidget#technicalContent {background:#091323;}
            QLabel {color:#B6C9DF;background:transparent;}
            QLabel#pageTitle, QLabel#sectionTitle, QLabel#definitionTerm {color:#F8FAFC;}
            QLabel#definitionText, QLabel#bodyText, QLabel#pageSubtitle {color:#B6C9DF;}
            QFrame#technicalCard {background:#13243B;border:1px solid #36516D;border-radius:12px;}
            QLineEdit,QComboBox {background:#1C3048;color:#E5EEF9;border:1px solid #36516D;padding:10px;border-radius:7px;}
            QPushButton {background:#1769AA;color:white;padding:10px;border-radius:7px;font-weight:700;}
        """)
        root = QVBoxLayout(content)
        root.setContentsMargins(28, 24, 28, 30)
        root.setSpacing(18)
        root.addLayout(page_heading("Anatomía del sistema",
            "07 / REFERENCIA TÉCNICA · Arquitectura, memoria, fundamentos y trazabilidad."))
        def panel(title, detail, color="#38BDF8"):
            card=QFrame(); card.setObjectName("technicalCard")
            layout=QVBoxLayout(card)
            heading=QLabel(title); heading.setWordWrap(True)
            heading.setStyleSheet(f"color:{color};font-size:19px;font-weight:800;")
            body=QLabel(detail); body.setWordWrap(True)
            layout.addWidget(heading); layout.addWidget(body); layout.addStretch()
            return card
        root.addWidget(section_title("Arquitectura funcional"))
        flow=QHBoxLayout()
        for title,detail,color in (
            ("01 · Entrada","Fotografía guardada o dibujo manual. Matriz binaria 8×8.","#38BDF8"),
            ("02 · Procesamiento","Tres CNN en inferencia. En la ruta fotográfica también se puede enviar la matriz al Arduino.","#60A5FA"),
            ("03 · Salida","Clase, carácter y dirección EPROM. El circuito devuelve un código de seis bits.","#A78BFA")):
            flow.addWidget(panel(title,detail,color),1)
        root.addLayout(flow)
        models=QHBoxLayout()
        for title,detail,color in (
            ("Compacta V3","Reconocimiento de caracteres.","#60A5FA"),
            ("Profunda V3","Reconocimiento de caracteres.","#2DD4BF"),
            ("Emuladora B3.4","Aproxima la decisión del comparador matemático.","#A78BFA"),
            ("Comparador físico","Respuesta del circuito mediante Arduino; requiere conexión real.","#FBBF24")):
            models.addWidget(panel(title,detail,color),1)
        root.addLayout(models)
        root.addWidget(section_title("Explorador de memoria EPROM"))
        memory=QFrame(); memory.setObjectName("technicalCard")
        ml=QVBoxLayout(memory)
        selector=QComboBox()
        for char in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if char in self.data.class_by_char: selector.addItem(char)
        ml.addWidget(selector)
        matrix_row=QHBoxLayout()
        cells=[]
        grid=QGridLayout(); grid.setSpacing(3)
        for r in range(8):
            for col in range(8):
                cell=QLabel("0"); cell.setFixedSize(27,27); cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
                grid.addWidget(cell,r,col); cells.append(cell)
        matrix_row.addLayout(grid)
        info=QLabel(); info.setWordWrap(True); info.setStyleSheet("font-size:17px;color:#7DD3FC;padding:12px;")
        matrix_row.addWidget(info,1); ml.addLayout(matrix_row)
        def show_memory():
            char=selector.currentText()
            p=self.data.class_by_char.get(char,{})
            matrix=p.get("matriz")
            if matrix is None: return
            from ..servicios.vision import matriz_a_bytes
            import numpy as np
            arr=np.asarray(matrix,dtype=np.uint8).reshape(8,8)
            index="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ".index(char)
            for cell,bit in zip(cells,arr.flat):
                cell.setText(str(int(bit)))
                cell.setStyleSheet("background:"+("#38BDF8;color:#091323;" if bit else "#1C3048;color:#B6C9DF;")+"border-radius:4px;")
            address=index*8
            info.setText(f"Carácter: {char} · Clase: {index}\nCódigo de salida: {index:06b}\nDirección EPROM: {address} / 0x{address:03X}\n8 bytes: "+" ".join(f"{b:02X}" for b in matriz_a_bytes(arr)))
        selector.currentIndexChanged.connect(show_memory)
        show_memory()
        root.addWidget(memory)
        root.addWidget(section_title("Preguntas frecuentes"))
        for question,answer in (
            ("¿Por qué tres CNN?","Dos reconocen caracteres; la tercera aproxima al comparador matemático. Sus objetivos de evaluación no son idénticos."),
            ("¿Qué significa la confianza?","Es una puntuación Softmax, no una garantía de acierto. El circuito físico no devuelve probabilidades Softmax."),
            ("¿Cómo se compara un patrón?","La distancia de Hamming cuenta los bits diferentes. El simulador elige la menor distancia y, en empate, la menor dirección EPROM."),
            ("¿Se entrena durante la feria?","No. Los modelos se usan únicamente para inferencia. La comunicación física requiere validar el circuito conectado.")):
            root.addWidget(panel(question,answer))
        root.addWidget(section_title("Glosario técnico · busca un concepto"))
        search=QLineEdit(); search.setPlaceholderText("Buscar: convolución, Hamming, Softmax, EPROM…")
        root.addWidget(search)
        glossary=QGridLayout(); glossary.setSpacing(10)
        entries=[]
        for i,(term,definition) in enumerate(GLOSSARY):
            card=panel(term,definition)
            glossary.addWidget(card,i//2,i%2)
            entries.append((term,definition,card))
        root.addLayout(glossary)
        def filter_terms(query):
            import unicodedata
            def norm(s): return "".join(c for c in unicodedata.normalize("NFD",s.casefold()) if not unicodedata.combining(c))
            visible=0
            for term,definition,card in entries:
                match=norm(query) in norm(term+" "+definition)
                glossary.removeWidget(card)
                card.setVisible(match)
                if match:
                    glossary.addWidget(card,visible//2,visible%2); visible+=1
        search.textChanged.connect(filter_terms)
        root.addWidget(section_title("Integridad de recursos"))
        status=self.data.project_status()
        status_panel=QWidget(); status_layout=QGridLayout(status_panel)
        for i,(key,available) in enumerate(status.items()):
            label=QLabel(("●  " if available else "○  ")+key.replace("_"," "))
            label.setStyleSheet("color:"+("#34D399" if available else "#FBBF24")+";")
            status_layout.addWidget(label,i//3,i%3)
        toggle=QPushButton("Mostrar / ocultar recursos técnicos")
        root.addWidget(toggle); root.addWidget(status_panel); status_panel.hide()
        toggle.clicked.connect(lambda:status_panel.setVisible(status_panel.isHidden()))
        root.addStretch()
        scroll.setWidget(content)
