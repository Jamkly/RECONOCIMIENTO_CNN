from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from .reconocimiento import InferenceWorker
from .resultados_feria import ExhibitionCard
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QGridLayout,
    QFrame, QProgressBar, QScrollArea, QPushButton, QComboBox, QSlider, QSpinBox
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


class Challenge(QWidget):
    def __init__(self, data):
        super().__init__()
        self.data=data
        self.worker=None
        self.rng=np.random.default_rng()
        self.setStyleSheet("""
            QLabel {color:#B6C9DF;}
            QFrame#challengePanel {background:#13243B;border:1px solid #36516D;border-radius:12px;}
            QPushButton {background:#1769AA;color:white;border-radius:8px;padding:9px;font-weight:700;}
            QPushButton:disabled {background:#334155;color:#94A3B8;}
            QComboBox {background:#1C3048;color:#E5EEF9;padding:8px;}
        """)
        root=QVBoxLayout(self)
        controls=QHBoxLayout()
        self.selector=QComboBox()
        for p in data.classes: self.selector.addItem(p["caracter"],p)
        self.mode=QComboBox()
        for name in ("Cambiar bits","Eliminar trazos","Agregar ruido","Desplazar carácter"): self.mode.addItem(name)
        controls.addWidget(self.selector,1); controls.addWidget(self.mode,2)
        root.addLayout(controls)
        self.level=QSlider(Qt.Orientation.Horizontal)
        self.level.setRange(0,64); self.level.setValue(5)
        self.level_label=QLabel()
        root.addWidget(self.level_label); root.addWidget(self.level)
        self.shift_panel=QWidget()
        shift_layout=QHBoxLayout(self.shift_panel)
        self.dx=QSpinBox(); self.dy=QSpinBox()
        for spin in (self.dx,self.dy):
            spin.setRange(-7,7)
            spin.setStyleSheet("background:#1C3048;color:#E5EEF9;padding:8px;")
            spin.valueChanged.connect(self.refresh)
        shift_layout.addWidget(QLabel("Horizontal (− izquierda / + derecha)"))
        shift_layout.addWidget(self.dx)
        shift_layout.addWidget(QLabel("Vertical (− arriba / + abajo)"))
        shift_layout.addWidget(self.dy)
        root.addWidget(self.shift_panel)
        row=QHBoxLayout()
        self.cells=[]
        for title in ("Patrón original","Entrada alterada","Mapa de diferencias"):
            panel=QFrame(); panel.setObjectName("challengePanel")
            layout=QVBoxLayout(panel)
            label=QLabel(title); label.setStyleSheet("font-size:18px;font-weight:700;color:#F8FAFC;")
            layout.addWidget(label,alignment=Qt.AlignmentFlag.AlignCenter)
            grid=QGridLayout(); grid.setSpacing(3)
            matrix=[]
            for r in range(8):
                line=[]
                for col in range(8):
                    cell=QLabel("0"); cell.setFixedSize(29,29)
                    cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    grid.addWidget(cell,r,col); line.append(cell)
                matrix.append(line)
            layout.addLayout(grid)
            row.addWidget(panel,1); self.cells.append(matrix)
        root.addLayout(row)
        self.detail=QLabel(); self.detail.setWordWrap(True); root.addWidget(self.detail)
        buttons=QHBoxLayout()
        self.shuffle=QPushButton("Generar otra perturbación")
        self.reset=QPushButton("Restaurar original")
        self.run_button=QPushButton("Poner a prueba las 3 CNN")
        for b in (self.shuffle,self.reset,self.run_button): buttons.addWidget(b)
        root.addLayout(buttons)
        cards=QHBoxLayout()
        self.cards={}
        for key,title,color in (("COMPACTA","CNN COMPACTA","#60A5FA"),("PROFUNDA","CNN PROFUNDA","#2DD4BF"),("EMULADORA","CNN EMULADORA","#A78BFA")):
            card=ExhibitionCard(title,color); self.cards[key]=card; cards.addWidget(card,1)
        root.addLayout(cards)
        self.status=QLabel(); self.status.setWordWrap(True); root.addWidget(self.status)
        self.selector.currentIndexChanged.connect(self.new_noise)
        self.mode.currentIndexChanged.connect(self.new_noise)
        self.level.valueChanged.connect(self.refresh)
        self.shuffle.clicked.connect(self.new_noise)
        self.reset.clicked.connect(self.restore)
        self.run_button.clicked.connect(self.run)
        self.selector.setCurrentIndex(max(0,self.selector.findText("A")))
        self.new_noise()

    def restore(self):
        self.level.setValue(0)
        self.dx.setValue(0)
        self.dy.setValue(0)
        self.refresh()

    def new_noise(self,*_):
        self.order=self.rng.permutation(64)
        self.refresh()

    def refresh(self,*_):
        p=self.selector.currentData()
        if p is None:
            self.run_button.setEnabled(False); return
        self.base=np.asarray(p["matriz"],dtype=np.uint8).reshape(8,8)
        flat=self.base.flatten()
        order=getattr(self,"order",np.arange(64))
        mode=self.mode.currentIndex()
        shifting=mode==3
        self.shift_panel.setVisible(shifting)
        self.level.setVisible(not shifting)
        self.shuffle.setVisible(not shifting)
        if shifting:
            dx,dy=self.dx.value(),self.dy.value()
            self.matrix=np.zeros_like(self.base)
            for r,col in np.argwhere(self.base==1):
                nr,nc=int(r)+dy,int(col)+dx
                if 0<=nr<8 and 0<=nc<8:
                    self.matrix[nr,nc]=1
            lost=int(self.base.sum())-int(self.matrix.sum())
            self.level_label.setText(f"Desplazamiento: X={dx:+d}, Y={dy:+d} casillas · píxeles recortados: {lost}")
        else:
            eligible=order if mode==0 else order[flat[order]==(1 if mode==1 else 0)]
            n=min(self.level.value(),len(eligible))
            flat[eligible[:n]]=1-flat[eligible[:n]]
            self.matrix=flat.reshape(8,8)
            self.level_label.setText(f"Perturbación solicitada: {self.level.value()} bits · aplicados: {n}/64 ({n/64:.1%})")
        diff=self.base!=self.matrix
        n=int(diff.sum())
        for k,array in enumerate((self.base,self.matrix,diff)):
            for r in range(8):
                for col in range(8):
                    v=int(array[r,col])
                    color=("#F59E0B" if k==2 else "#38BDF8") if v else "#1C3048"
                    cell=self.cells[k][r][col]; cell.setText(str(v))
                    cell.setStyleSheet(f"background:{color};color:{'#091323' if v else '#A5B8D0'};border-radius:4px;font-weight:700;")
        self.detail.setText(f"Objetivo original: {p['caracter']} · Distancia de Hamming: {n} bits. Naranja = posición modificada.")
        for card in self.cards.values(): card.clear()
        self.status.setText("Ejecuta las redes para comprobar si conservan el carácter original.")

    def run(self):
        if self.worker is not None and self.worker.isRunning(): return
        for w in (self.selector,self.mode,self.level,self.dx,self.dy,self.shuffle,self.reset,self.run_button): w.setEnabled(False)
        for card in self.cards.values(): card.clear("PROCESANDO")
        self.worker=InferenceWorker(self.matrix.copy())
        self.worker.completed.connect(self.results)
        self.worker.failed.connect(self.error)
        self.worker.finished.connect(self.unlock)
        self.status.setText("Calculando predicciones reales…")
        self.worker.start()

    def unlock(self):
        for w in (self.selector,self.mode,self.level,self.dx,self.dy,self.shuffle,self.reset,self.run_button): w.setEnabled(True)

    def error(self,message):
        for card in self.cards.values(): card.clear("ERROR")
        self.status.setText("No se pudo ejecutar la inferencia: "+message)

    def results(self,result):
        target=self.selector.currentData()["caracter"]
        count=0
        for key,card in self.cards.items():
            card.set_result(result[key])
            match=result[key][0]["character"]==target
            count+=int(match)
            card.state.setText("CONSERVA EL ORIGINAL" if match else "CAMBIA DE CLASE")
            card.state.setStyleSheet("color:"+("#34D399" if match else "#FBBF24")+";font-weight:700;")
        self.status.setText(f"{count}/3 redes conservan «{target}». La emuladora aproxima al comparador matemático; conservar el original no equivale a medir su exactitud de emulación. Con ruido intenso, el símbolo puede perder su identidad.")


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
        content.setObjectName("robustV4")
        content.setStyleSheet("QWidget#robustV4 {background:#091323;} QLabel#pageTitle, QLabel#sectionTitle {color:#F8FAFC;} QLabel#pageSubtitle {color:#B6C9DF;}")
        root = QVBoxLayout(content)
        root.setContentsMargins(28, 24, 28, 30)
        root.setSpacing(15)
        root.addLayout(page_heading(
            "¿Puedes engañar a la inteligencia artificial?",
            "Se mide cuánto conservan las CNN su capacidad de reconocer caracteres cuando la matriz 8×8 presenta modificaciones controladas."
        ))

        root.addWidget(Challenge(self.data))
        toggle=QPushButton("Consultar evaluación científica de robustez")
        root.addWidget(toggle)
        technical=QWidget()
        technical_layout=QVBoxLayout(technical)
        technical_layout.setContentsMargins(0,0,0,0)
        root.addWidget(technical)
        technical.hide()
        toggle.clicked.connect(lambda:technical.setVisible(technical.isHidden()))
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
        technical_layout.addLayout(summary)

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
        technical_layout.addWidget(explanation)

        technical_layout.addWidget(section_title("Resultados por tipo de prueba"))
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
        technical_layout.addLayout(header)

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
            technical_layout.addWidget(row)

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
        technical_layout.addWidget(method)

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
        technical_layout.addWidget(warning)
        root.addStretch()
        scroll.setWidget(content)
