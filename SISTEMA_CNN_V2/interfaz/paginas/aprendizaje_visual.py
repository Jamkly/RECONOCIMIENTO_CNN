import csv
import json
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QSlider
from PySide6.QtCore import Qt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.colors import to_rgb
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
        with (ROOT.parent/"memoria"/"patrones.json").open(encoding="utf-8-sig") as f:
            self.patterns={p["caracter"]:np.array(p["matriz"]) for p in json.load(f)["patrones"]}
        self.character=QComboBox()
        self.character.addItems([x for x in CLASSES if x in self.patterns])
        self.character.setCurrentText("A")
        controls=QHBoxLayout()
        controls.addWidget(self.character)
        controls.addWidget(self.selector)
        root.insertLayout(0,controls)
        self.character.currentTextChanged.connect(lambda _: self.draw(self.selector.currentIndex()))
        self.canvas.setMinimumHeight(450)
        self.note = QLabel("Ejemplo didáctico: filtros manuales, no pesos ni activaciones extraídos de nuestras CNN.")
        self.note.setWordWrap(True)
        root.addWidget(self.note)
        self.selector.currentIndexChanged.connect(self.draw)
        self.draw(0)

    def draw(self, index):
        a = self.patterns[self.character.currentText()]
        k = np.array([[-1,0,1],[-1,0,1],[-1,0,1]])
        if index == 1: k = k.T
        if index == 2: k = np.array([[2,1,0],[1,0,-1],[0,-1,-2]])
        padded = np.pad(a,1)
        feature = np.array([[np.sum(padded[i:i+3,j:j+3]*k) for j in range(8)] for i in range(8)])
        relu = np.maximum(feature,0)
        pool = relu.reshape(4,2,4,2).max(axis=(1,3))
        self.fig.clear()
        ax=self.fig.add_subplot(111)
        ax.set_xlim(0, 60); ax.set_ylim(0, 23); ax.set_aspect("equal"); ax.axis("off")
        stages=[(a,"Entrada"),(k,"Filtro"),(feature,"Convolución"),(relu,"ReLU"),(pool,"MaxPooling")]
        for i,(data,title) in enumerate(stages):
            x=1+i*12
            ax.text(x+5,22,title,ha="center",color="#F8FAFC",weight="bold",fontsize=11)
            n=len(data); step=10/n
            for r in range(n):
                for col in range(n):
                    v=data[r,col]
                    base=np.array(to_rgb("#1C3048"))
                    target=np.array(to_rgb("#FB923C" if v<0 else "#38BDF8"))
                    strength=min(1,abs(v)/(1 if i==0 else 4))
                    color=base*(1-strength)+target*strength
                    ax.add_patch(FancyBboxPatch((x+col*step,11+(n-1-r)*step),step*.91,step*.91,boxstyle="round,pad=0,rounding_size=0.15",facecolor=color,edgecolor="none"))
                    if i in (1,4): ax.text(x+(col+.45)*step,11+(n-r-.55)*step,str(v),ha="center",va="center",color="#F8FAFC",fontsize=10)
            ax.text(x+5,10.3,f"{n} × {n}",ha="center",color="#B6C9DF",fontsize=9)
            if i<4: ax.text(x+11,16,"→",ha="center",color="#7DD3FC",fontsize=16)
        ax.text(30,9.2,"Azul: respuesta positiva   ·   Naranja: respuesta negativa",ha="center",color="#B6C9DF",fontsize=10)
        groups=[(10,np.linspace(1.7,7.5,8),"Flatten","#38BDF8"),(30,np.linspace(2,7.2,5),"Dense","#60A5FA"),(50,np.linspace(2,7.2,4),"Softmax · 36 clases","#A78BFA")]
        for (x,ys,_,color),(xx,yys,_,_) in zip(groups,groups[1:]):
            for y in ys:
                for yy in yys: ax.plot([x,xx],[y,yy],color=color,alpha=.22,lw=.8)
        for j,(x,ys,title,color) in enumerate(groups):
            for i,y in enumerate(ys):
                ax.add_patch(Circle((x,y),.35 if j==0 else .6,color=color))
                if j==2: ax.text(x,y,["0","A","…","Z"][i],ha="center",va="center",color="#091323",weight="bold")
            ax.text(x,.5,title,ha="center",color="#B6C9DF",fontsize=10)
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
        ax=self.conf.add_subplot(122)
        stats=self.conf.add_subplot(121)
        stats.axis("off")
        total=int(m.sum()); correct=int(np.trace(m))
        stats.text(.05,.92,"Evaluación final",transform=stats.transAxes,color="#F8FAFC",fontsize=17,weight="bold")
        stats.text(.05,.76,f"{correct/total:.2%}" if total else "—",transform=stats.transAxes,color=COLORS[self.index],fontsize=30,weight="bold")
        stats.text(.05,.65,f"{total:,} muestras  ·  {correct:,} aciertos  ·  {total-correct:,} errores",transform=stats.transAxes,color="#B6C9DF",fontsize=11)
        stats.text(.05,.52,"Confusiones más frecuentes",transform=stats.transAxes,color="#F8FAFC",fontsize=13,weight="bold")
        errors=sorted([(int(m[r,c]),r,c) for r in range(36) for c in range(36) if r!=c and m[r,c]],reverse=True)[:5]
        for i,(count,r,c) in enumerate(errors):
            stats.text(.05,.43-i*.075,f"{CLASSES[r]} → {CLASSES[c]}     {count} muestras",transform=stats.transAxes,color="#FBBF24",fontsize=12)
        if not errors: stats.text(.05,.43,"Sin confusiones",transform=stats.transAxes,color="#2DD4BF")
        self.matrix_axis=ax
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
        if self.matrix is None or event.inaxes is None or event.inaxes != getattr(self,"matrix_axis",None) or event.xdata is None or event.ydata is None: return
        r,c=round(event.ydata),round(event.xdata)
        if 0<=r<36 and 0<=c<36:
            self.summary.setText(f"Objetivo {CLASSES[r]} → predicción {CLASSES[c]}: {self.matrix[r,c]} muestras.  |  "+self.base)
