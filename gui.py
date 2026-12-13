import argparse
import sys
from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication,QCheckBox,QWidget,QLabel,QLineEdit,QPushButton,QComboBox,
                               QDoubleSpinBox,QHBoxLayout,QVBoxLayout,QFileDialog,QFormLayout,
                               QTableWidget,QTableWidgetItem,QHeaderView,QAbstractItemView)
from src.categories import NAMES


class Worker(QThread):
    image = Signal(QImage,list,float)
    error = Signal(str)

    def __init__(self,source,weights,backend,output,score,deduplicate):
        super().__init__()
        self.args = source,weights,backend,output
        self.deduplicate = deduplicate
        self.speed = 1.0
        self.score = score
        self.pending = False
        self.logs = 'runs/gui_ssdlite' if weights=='ssdlite' else 'runs/gui'

    def send(self,frame,counts,fps):
        if not self.pending:
            self.pending = True
            h,w = frame.shape[:2]
            self.image.emit(QImage(frame.data,w,h,frame.strides[0],
                                   QImage.Format_BGR888).copy(),counts,fps)

    def run(self):
        try:
            from video import stream
            if self.isInterruptionRequested():
                return
            stream(*self.args,speed=lambda:self.speed,deduplicate=self.deduplicate,threshold=lambda:self.score,callback=self.send,
                   stopped=self.isInterruptionRequested,logs=self.logs)
        except Exception as e:
            self.error.emit(str(e))


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.closing = False
        self.setWindowTitle('MultiTask Vision • Анализ видео')
        self.resize(1140,660)
        self.setStyleSheet("""
            QWidget { background:#101a28; color:#e4edf5; font:10pt 'Segoe UI'; }
            QLineEdit,QComboBox,QDoubleSpinBox,QTableWidget {background:#18283b;
              border:1px solid #33475e; border-radius:5px; padding:5px;}
            QPushButton { background:#30465e; border-radius:5px; padding:8px 12px;}
            QPushButton#go { background:#49d9b1; color:#102636; font-weight:bold;}
            QPushButton:disabled {background:#213144; color:#7f93a8;}
            QHeaderView::section {background:#243850; padding:6px; border:none;}
            QLabel#heading {font:bold 17pt 'Segoe UI';}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22,18,22,18)
        title = QLabel('MultiTask Vision     /     Детекция и классификация')
        title.setObjectName('heading')
        layout.addWidget(title)
        line = QHBoxLayout()
        layout.addLayout(line,1)
        self.preview = QLabel('Выберите веса и источник видео')
        self.preview.setMinimumSize(560,350)
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setStyleSheet('background:#080f19;border-radius:8px;color:#99aec3')
        line.addWidget(self.preview,1)
        sidebar = QWidget()
        sidebar.setFixedWidth(360)
        line.addWidget(sidebar)
        side = QVBoxLayout(sidebar)
        self.inputs = QWidget()
        form = QFormLayout(self.inputs)
        form.setContentsMargins(0,0,0,0)
        self.weights,self.source,self.output = QLineEdit(),QLineEdit('0'),QLineEdit()
        self.output.setPlaceholderText('Без записи')
        self.mode = QComboBox()
        self.mode.addItems(['Своя сеть • .pt','SSDLite • COCO'])
        form.addRow('Модель',self.mode)
        for label,field,mask in [('Веса',self.weights,'Checkpoint (*.pt)'),
                                 ('Источник',self.source,'Видео (*.mp4 *.avi *.mkv *.mov *.webm)'),
                                 ('Запись',self.output,'Видео (*.mp4)')]:
            row = QHBoxLayout()
            row.addWidget(field)
            button = QPushButton('…')
            button.clicked.connect(lambda _,f=field,m=mask:self.choose(f,m))
            row.addWidget(button)
            form.addRow(label,row)
            if field is self.weights:
                self.mode.currentIndexChanged.connect(lambda i: self.weights.setDisabled(bool(i)))
                self.mode.currentIndexChanged.connect(lambda i,b=button: b.setDisabled(bool(i)))
        self.backend = QComboBox()
        self.backend.addItems(['auto','cpu','cuda'])
        form.addRow('Устройство',self.backend)
        self.clean = QCheckBox('Убирать дубли рамок')
        self.clean.setChecked(True)
        form.addRow(self.clean)
        side.addWidget(self.inputs)
        self.score = QDoubleSpinBox()
        self.score.setDecimals(3)
        self.score.setRange(.001,1)
        self.score.setSingleStep(.05)
        self.score.setValue(.35)
        self.score.valueChanged.connect(self.change_score)
        opts = QFormLayout()
        opts.addRow('Порог уверенности',self.score)
        self.speed = QComboBox()
        for factor in (.25,.5,.75,1,1.25,1.5,2,4,0):
            self.speed.addItem(str(factor).replace('.',',')+'×' if factor else 'Максимум',factor)
        self.speed.setCurrentIndex(3)
        self.speed.currentIndexChanged.connect(self.change_speed)
        self.speed.setToolTip('Скорость просмотра файла. Запись сохраняет исходную частоту кадров.')
        self.source.textChanged.connect(lambda value:self.speed.setEnabled(not value.isdigit()))
        self.speed.setEnabled(not self.source.text().isdigit())
        opts.addRow('Скорость видео',self.speed)
        side.addLayout(opts)
        buttons = QHBoxLayout()
        self.start,self.stop = QPushButton('Старт'),QPushButton('Стоп')
        self.start.setObjectName('go')
        self.start.clicked.connect(self.begin)
        self.stop.clicked.connect(self.cancel)
        self.stop.setEnabled(False)
        for b in [self.start,self.stop]:
            buttons.addWidget(b)
        side.addLayout(buttons)
        side.addWidget(QLabel('Объекты в текущем кадре'))
        self.grid = QTableWidget(5,2)
        self.grid.setHorizontalHeaderLabels(['Категория','Количество'])
        self.grid.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.grid.verticalHeader().hide()
        self.grid.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.grid.setShowGrid(False)
        for i,name in enumerate(NAMES):
            self.grid.setItem(i,0,QTableWidgetItem(name))
            self.grid.setItem(i,1,QTableWidgetItem('–'))
        side.addWidget(self.grid)
        self.status = QLabel('Готово   •   Последовательное чтение')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def choose(self,field,mask):
        dialog = QFileDialog.getSaveFileName if field is self.output else QFileDialog.getOpenFileName
        path,_ = dialog(self,'Выбор файла','',mask)
        if path:
            field.setText(path)

    def change_score(self,v):
        if self.worker:
            self.worker.score = v

    def change_speed(self):
        if self.worker:
            self.worker.speed = self.speed.currentData()

    def begin(self):
        if not self.source.text().strip():
            self.status.setText('Выберите видео через «…» или введите номер камеры, например 0.')
            self.source.setFocus()
            return
        self.worker = Worker(self.source.text(),'ssdlite' if self.mode.currentIndex() else self.weights.text(),self.backend.currentText(),
                             self.output.text(),self.score.value(),self.clean.isChecked())
        self.change_speed()
        if hasattr(self, 'logs'):
            self.worker.logs = self.logs
        self.worker.image.connect(self.render_frame)
        self.worker.error.connect(self.failed)
        self.worker.finished.connect(self.done)
        self.start.setEnabled(False)
        self.inputs.setEnabled(False)
        self.stop.setEnabled(True)
        self.status.setText('Загрузка модели…')
        self.worker.start()

    def failed(self,msg):
        self.status.setText('Ошибка • '+msg[:400])

    def render_frame(self,img,counts,fps):
        self.preview.setPixmap(QPixmap.fromImage(img).scaled(self.preview.size(),
                              Qt.KeepAspectRatio,Qt.SmoothTransformation))
        for i,n in enumerate(counts):
            self.grid.item(i,1).setText(str(n))
        self.status.setText(f'Скорость обработки   •   {fps:.1f} FPS   •   Последовательное чтение')
        self.worker.pending = False

    def cancel(self):
        self.worker.requestInterruption()
        self.stop.setEnabled(False)

    def done(self):
        if not self.status.text().startswith('Ошибка'):
            self.status.setText('Завершено')
        self.start.setEnabled(True)
        self.inputs.setEnabled(True)
        self.stop.setEnabled(False)
        if self.closing:
            self.close()

    def closeEvent(self,event):
        if self.worker and self.worker.isRunning():
            self.closing = True
            self.cancel()
            event.ignore()
        else:
            event.accept()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MultiTask Vision GUI')
    parser.add_argument('--weights',default='')
    parser.add_argument('--source',default='0')
    parser.add_argument('--threshold',type=float,default=.35)
    args = parser.parse_args()
    app = QApplication(sys.argv)
    window = Window()
    if args.weights == 'ssdlite':
        window.mode.setCurrentIndex(1)
    else:
        window.weights.setText(args.weights)
    window.score.setValue(args.threshold)
    window.source.setText(args.source)
    window.show()
    window.raise_()
    window.activateWindow()
    print('MultiTask Vision: window ready',flush=True)
    sys.exit(app.exec())



