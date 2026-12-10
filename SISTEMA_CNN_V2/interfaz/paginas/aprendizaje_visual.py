import csv
import json
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QSlider
from PySide6.QtCore import Qt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2] / "resultados"
COLORS = ["#60A5FA", "#2DD4BF", "#A78BFA"]
CLASSES = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def canvas():
    fig = Figure(figsize=(10, 3), facecolor="#13243B", layout="constrained")
    widget = FigureCanvasQTAgg(fig)
    widget.setMinimumHeight(290)
    return fig, widget

def axis_style(ax):
    ax.set_facecolor("#091323")
    ax.tick_params(colors="#B6C9DF", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#36516D")
    ax.xaxis.label.set_color("#B6C9DF")
    ax.yaxis.label.set_color("#B6C9DF")
    ax.title.set_color("#F8FAFC")

class DemoCNN(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        self.fig, self.canvas = canvas()
        root.addWidget(self.canvas)
        self.selector = QComboBox()
        self.selector.addItems(["Filtro vertical", "Filtro horizontal", "Filtro diagonal"])
        root.addWidget(self.selector)
        self.note = QLabel("Ejemplo didáctico: filtros manuales, no pesos ni activaciones extraídos de nuestras CNN.")
        self.note.setWordWrap(True)
        root.addWidget(self.note)
        self.selector.currentIndexChanged.connect(self.draw)
        self.draw(0)

    def draw(self, index):
        a = np.array([[0,0,1,1,1,0,0,0],[0,1,0,0,0,1,0,0],[0,1,0,0,0,1,0,0],[0,1,1,1,1,1,0,0],[0,1,0,0,0,1,0,0],[0,1,0,0,0,1,0,0],[0,1,0,0,0,1,0,0],[0,0,0,0,0,0,0,0]])
        k = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
        if index == 1: k = k.T
        if index == 2: k = np.array([[2,1,0],[1,0,-1],[0,-1,-2]])
        padded = np.pad(a,1)
        feature = np.array([[np.sum(padded[i:i+3,j:j+3]*k) for j in range(8)] for i in range(8)])
        relu = np.maximum(feature,0)
        pool = relu.reshape(4,2,4,2).max(axis=(1,3))
        self.fig.clear()
        for i,(data,title) in enumerate([(a,"1. Entrada 8×8"),(k,"2. Filtro 3×3"),(feature,"3. Convolución"),(relu,"4. ReLU"),(pool,"5. MaxPooling")]):
            ax = self.fig.add_subplot(1,5,i+1)
            axis_style(ax)
            ax.imshow(data,cmap="coolwarm" if i in (1,2) else "Blues",interpolation="nearest")
            ax.set_title(title,fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
            if i==1:
                for r in range(3):
                    for c in range(3): ax.text(c,r,str(k[r,c]),ha="center",va="center",color="#111827",fontsize=10)
        self.canvas.draw_idle()

class RegistrosVisuales(QWidget):
    def __init__(self):
        super().__init__()
        root = QVBoxLayout(self)
        self.selector = QComboBox()
        self.selector.addItems(["CNN compacta","CNN profunda","CNN emuladora"])
        root.addWidget(self.selector)
        self.fig, self.curves = canvas()
        root.addWidget(self.curves)
        self.epoch = QSlider(Qt.Orientation.Horizontal)
        root.addWidget(self.epoch)
        self.info = QLabel()
        root.addWidget(self.info)
        self.conf, self.heat = canvas()
        self.heat.setMinimumHeight(490)
        root.addWidget(self.heat)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        self.selector.currentIndexChanged.connect(self.load)
        self.epoch.valueChanged.connect(self.draw_curves)
        self.heat.mpl_connect("motion_notify_event",self.hover)
        self.load(0)

    def load(self,index):
        self.index=index
        self.history={}
        self.matrix=None
        try:
            if index<2:
                name=("compacta","profunda")[index]
                folder=ROOT/"reconocimiento"/"v3"
                hp=folder/"etapa8"/f"historial_{name}_v3.json"
                with (folder/"etapa9"/f"predicciones_{name}.csv").open(encoding="utf-8-sig",newline="") as f:
                    m=np.zeros((36,36),dtype=int)
                    for row in csv.DictReader(f):
                        m[CLASSES.index(row["Caracter_real"]),CLASSES.index(row["Caracter_predicho"])]+=1
            else:
                folder=ROOT/"emuladora"/"piloto_v1"
                hp=folder/"sin_pesos"/"historial_sin_pesos_v1.json"
                with (folder/"evaluacion_final_sin_pesos"/"matriz_confusion_v1.csv").open(encoding="utf-8-sig",newline="") as f:
                    rows=list(csv.reader(f))
                    if rows[0][1:]!=CLASSES or [r[0] for r in rows[1:]]!=CLASSES: raise ValueError("Orden de clases inesperado")
                    m=np.array([[int(x) for x in r[1:]] for r in rows[1:]])
            with hp.open(encoding="utf-8-sig") as f: self.history=json.load(f)
            self.matrix=m
            self.epoch.blockSignals(True)
            self.epoch.setRange(1,len(self.history["accuracy"]))
            self.epoch.setValue(self.epoch.maximum())
            self.epoch.blockSignals(False)
            self.draw_curves(self.epoch.value())
            self.draw_matrix()
        except (OSError,ValueError,KeyError,TypeError) as e:
            self.fig.clear(); self.conf.clear()
            self.curves.draw_idle(); self.heat.draw_idle()
            self.info.setText("Registro no disponible: "+str(e))
            self.summary.clear()

    def draw_curves(self,n):
        if not self.history: return
        self.fig.clear()
        for i,(key,title) in enumerate([("accuracy","Exactitud"),("loss","Pérdida")]):
            ax=self.fig.add_subplot(1,2,i+1)
            axis_style(ax)
            for prefix,color,legend in [("",COLORS[self.index],"Entrenamiento"),("val_","#FBBF24","Validación")]:
                values=self.history[prefix+key]
                ax.plot(range(1,len(values)+1),values,color=color,alpha=.25)
                ax.plot(range(1,n+1),values[:n],color=color,linewidth=2,label=legend)
            ax.set_title(title); ax.set_xlabel("Época")
            ax.grid(alpha=.15)
            ax.legend(facecolor="#13243B",labelcolor="#E5EEF9",fontsize=8)
        self.info.setText(f"Época {n} / {len(self.history['accuracy'])} · Exactitud de validación: {self.history['val_accuracy'][n-1]:.2%} · Loss: {self.history['val_loss'][n-1]:.5f}")
        self.curves.draw_idle()

    def draw_matrix(self):
        m=self.matrix
        self.conf.clear()
        ax=self.conf.add_subplot(111)
        axis_style(ax)
        norm=np.divide(m,m.sum(axis=1,keepdims=True),out=np.zeros_like(m,dtype=float),where=m.sum(axis=1,keepdims=True)!=0)
        cmap=LinearSegmentedColormap.from_list("feria",["#091323",COLORS[self.index]])
        im=ax.imshow(norm,vmin=0,vmax=1,cmap=cmap,interpolation="nearest")
        ax.set_xticks(range(36),CLASSES,fontsize=7)
        ax.set_yticks(range(36),CLASSES,fontsize=7)
        ax.set_xlabel("Predicción"); ax.set_ylabel("Clase real / objetivo")
        ax.set_title("Matriz de confusión · normalizada por fila")
        for r,c in zip(*np.where((m>0)&(~np.eye(36,dtype=bool)))):
            ax.scatter(c,r,s=9,facecolors="none",edgecolors="#FBBF24",linewidths=.7)
        cb=self.conf.colorbar(im,ax=ax,fraction=.035,pad=.03)
        cb.ax.tick_params(colors="#B6C9DF")
        self.base=f"{int(np.trace(m)):,} aciertos / {int(m.sum()):,} muestras · {int(m.sum()-np.trace(m)):,} errores. Círculos amarillos: confusiones. Pasa el cursor sobre una celda."
        self.summary.setText(self.base)
        self.heat.draw_idle()

    def hover(self,event):
        if self.matrix is None or event.inaxes is None or event.inaxes != self.conf.axes[0] or event.xdata is None or event.ydata is None: return
        r,c=round(event.ydata),round(event.xdata)
        if 0<=r<36 and 0<=c<36:
            self.summary.setText(f"Objetivo {CLASSES[r]} → predicción {CLASSES[c]}: {self.matrix[r,c]} muestras.  |  "+self.base)
