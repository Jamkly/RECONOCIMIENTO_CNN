from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QVBoxLayout, QHBoxLayout, QLabel, QProgressBar


class ExhibitionCard(QFrame):
    """Tarjeta compacta compartida por reconocimiento manual y fotografías."""
    def __init__(self, title, accent, physical=False):
        super().__init__()
        self.accent = accent
        self.physical = physical
        self.setObjectName("exhibitionCard")
        self.setStyleSheet(f"""
            QFrame#exhibitionCard {{ background: #FFFFFF; border: 1px solid #DCE5EF;
                border-top: 4px solid {accent}; border-radius: 12px; }}
            QLabel {{ color: #33445B; background: transparent; }}
            QLabel#exTitle {{ color: #142238; font-size: 13px; font-weight: 800; }}
            QLabel#exGlyph {{ color: {accent}; font-size: 48px; font-weight: 900; }}
            QLabel#exPercent {{ color: #142238; font-size: 24px; font-weight: 800; }}
            QLabel#exState {{ color: #52677F; font-size: 11px; font-weight: 700; }}
            QProgressBar {{ background: #E9EEF5; border: 0; border-radius: 5px; }}
            QProgressBar::chunk {{ background: {accent}; border-radius: 5px; }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(5)
        header = QLabel(title)
        header.setObjectName("exTitle")
        layout.addWidget(header)
        self.state = QLabel("PENDIENTE")
        self.state.setObjectName("exState")
        layout.addWidget(self.state)
        hero = QHBoxLayout()
        self.glyph = QLabel("—")
        self.glyph.setObjectName("exGlyph")
        self.glyph.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.glyph.setFixedWidth(76)
        hero.addWidget(self.glyph)
        detail = QVBoxLayout()
        self.percent = QLabel("—")
        self.percent.setObjectName("exPercent")
        self.address = QLabel("EPROM: —")
        self.address.setWordWrap(True)
        detail.addWidget(self.percent)
        detail.addWidget(self.address)
        hero.addLayout(detail, 1)
        layout.addLayout(hero)
        self.bars = []
        for i in range(3):
            label = QLabel(f"{i+1:02d}  —")
            bar = QProgressBar()
            bar.setRange(0, 10000)
            bar.setTextVisible(False)
            bar.setFixedHeight(7)
            layout.addWidget(label)
            layout.addWidget(bar)
            self.bars.append((label, bar))
            if physical:
                label.hide()
                bar.hide()
        self.note = QLabel("Sin respuesta física" if physical else "Probabilidades Softmax")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)

    def clear(self, state="PENDIENTE"):
        self.state.setText(state)
        self.glyph.setText("—")
        self.percent.setText("—")
        self.address.setText("EPROM: —")
        self.note.setText("Sin respuesta física" if self.physical else "Probabilidades Softmax")
        for i, (label, bar) in enumerate(self.bars):
            label.setText(f"{i+1:02d}  —")
            bar.setValue(0)

    def set_result(self, rows):
        if not rows:
            self.clear()
            return
        best = rows[0]
        self.state.setText("PREDICCIÓN LISTA")
        self.glyph.setText(str(best["character"]))
        self.percent.setText(f"{best['probability']:.2%}")
        self.address.setText(f"EPROM {best['address']} · 0x{best['address']:03X}")
        for i, (label, bar) in enumerate(self.bars):
            if i < len(rows):
                p = rows[i]
                label.setText(f"{i+1:02d}   {p['character']}   ·   {p['probability']:.4%}")
                bar.setValue(round(p["probability"] * 10000))
            else:
                label.setText("—")
                bar.setValue(0)

    def set_physical(self, result):
        self.state.setText("RESPUESTA RECIBIDA")
        self.glyph.setText(result.caracter or "—")
        self.percent.setText("Código " + str(result.direccion_codificada))
        self.address.setText("EPROM: —" if result.direccion_real is None else
                             f"EPROM {result.direccion_real} · 0x{result.direccion_real:03X}")
        self.note.setText(f"Salida A0–A5: {result.bits} (MSB a LSB) · Sin probabilidad Softmax")
