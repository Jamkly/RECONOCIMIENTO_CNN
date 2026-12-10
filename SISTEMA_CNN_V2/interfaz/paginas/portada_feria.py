from PySide6.QtCore import Qt, QTimer, Signal, QRectF, QPointF
from PySide6.QtGui import QPainter, QColor, QPen, QFont
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QFrame, QScrollArea
from ..servicios.datos import ProjectData


class Flujo(QWidget):
    def __init__(self, matrix):
        super().__init__()
        self.matrix = matrix
        self.phase = 0
        self.setMinimumHeight(240)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)

    def showEvent(self, event):
        super().showEvent(event)
        self.timer.start(40)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def tick(self):
        self.phase = (self.phase + 2) % 100
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = min(self.width()/840, self.height()/240)
        p.translate((self.width()-840*scale)/2, (self.height()-240*scale)/2)
        p.scale(scale, scale)
        def label(x,y,w,h,s,color,size=12):
            p.setPen(QColor(color))
            p.setFont(QFont("Segoe UI",size,QFont.Weight.Bold))
            p.drawText(QRectF(x,y,w,h),Qt.AlignmentFlag.AlignCenter,s)
        def block(x,y,w,h,color):
            p.setPen(QPen(QColor(color),1.2))
            p.setBrush(QColor("#13243B"))
            p.drawRoundedRect(QRectF(x,y,w,h),12,12)
        label(10,8,160,25,"01 / ENTRADA","#7DD3FC")
        for r in range(8):
            for c in range(8):
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#38BDF8" if self.matrix[r][c] else "#263A54"))
                p.drawRoundedRect(QRectF(24+c*16,45+r*16,13,13),3,3)
        label(10,180,160,25,"64 bits · 8 × 8","#A5B8D0")
        label(250,0,300,25,"02 / CUATRO SISTEMAS","#7DD3FC")
        for i,(name,color) in enumerate(zip(("CNN compacta","CNN profunda","CNN emuladora","Comparador físico"),("#60A5FA","#2DD4BF","#A78BFA","#FBBF24"))):
            y=30+i*49
            p.setPen(QPen(QColor(color),1.5))
            p.drawLine(QPointF(160,108),QPointF(250,y+20))
            p.drawLine(QPointF(550,y+20),QPointF(665,108))
            t=self.phase/100
            p.setBrush(QColor(color))
            p.drawEllipse(QPointF(160+90*t,108+(y+20-108)*t),3.5,3.5)
            p.drawEllipse(QPointF(550+115*t,y+20+(108-y-20)*t),3.5,3.5)
            block(250,y,300,40,color)
            label(250,y,300,40,name,color,13)
        block(665,62,160,92,"#38BDF8")
        label(665,70,160,32,"03 / SALIDA","#7DD3FC")
        label(665,101,160,40,"A–Z / 0–9","#F8FAFC",19)
        label(650,165,190,28,"Carácter + dirección","#A5B8D0",10)
        label(200,224,440,16,"Esquema conceptual · no representa una inferencia en vivo","#94A3B8",9)


class PortadaFeria(QWidget):
    navegar = Signal(int)
    tecnico = Signal()
    def __init__(self):
        super().__init__()
        self.setObjectName("feriaHome")
        self.setStyleSheet("""
        QWidget#feriaHome, QWidget#feriaContent {background:#091323;}
        QLabel {color:#E5EEF9; background:transparent;}
        QFrame#feriaPanel {background:#111F34; border:1px solid #263C57; border-radius:14px;}
        QPushButton {background:#1769AA; color:white; border:0; border-radius:9px; padding:12px; font-weight:700;}
        QPushButton:hover {background:#2488CC;}
        """)
        outer=QVBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        content=QWidget()
        content.setObjectName("feriaContent")
        scroll.setWidget(content)
        root=QVBoxLayout(content)
        root.setContentsMargins(28,22,28,24)
        root.setSpacing(12)
        def text(s,size,color="#E5EEF9",bold=False):
            l=QLabel(s)
            l.setWordWrap(True)
            l.setStyleSheet(f"font-size:{size}px;color:{color};font-weight:{700 if bold else 400};")
            return l
        root.addWidget(text("ETN 821  /  INTELIGENCIA ARTIFICIAL + ELECTRÓNICA DIGITAL",13,"#38BDF8",True))
        root.addWidget(text("De una imagen a una decisión inteligente.",34,"#F8FAFC",True))
        root.addWidget(text("¿Puede una red neuronal reconocer lo mismo que un circuito digital? Explora cómo cuatro sistemas interpretan una misma letra.",16,"#B6C9DF"))
        data=ProjectData()
        matrix=data.class_by_char.get("A",{}).get("matriz")
        if matrix is None:
            matrix=[[0]*8 for _ in range(8)]
        root.addWidget(Flujo(matrix), 1)
        metrics=QHBoxLayout()
        for value,desc in (("36","Letras y números"),("64","Bits de entrada"),("3","Redes neuronales"),("1","Comparador físico")):
            panel=QFrame()
            panel.setObjectName("feriaPanel")
            lay=QVBoxLayout(panel)
            lay.addWidget(text(value,30,"#38BDF8",True))
            lay.addWidget(text(desc,13,"#B6C9DF"))
            metrics.addWidget(panel,1)
        root.addLayout(metrics)
        actions=QHBoxLayout()
        for title,idx in (("Dibuja un carácter",1),("Prueba una fotografía",5),("Desafía a la IA",4)):
            b=QPushButton(title)
            b.clicked.connect(lambda checked=False,i=idx:self.navegar.emit(i))
            actions.addWidget(b,1)
        root.addLayout(actions)
        b=QPushButton("Explorar documentación técnica y glosario")
        b.clicked.connect(lambda:self.tecnico.emit())
        root.addWidget(b)

