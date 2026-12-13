"""Run the actual window against a local file and capture its Qt widgets."""
import argparse
from pathlib import Path
from PySide6.QtCore import QTimer
from gui import QApplication, Window


class Capture(Window):
    count = 0

    def render_frame(self,img,counts,fps):
        super().render_frame(img,counts,fps)
        self.count += 1
        if self.count in (3,15):
            assert self.grab().save(str(args.out/f'gui_{self.count}.png'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',default='runs/overfit/best.pt')
    p.add_argument('--source',default='runs/fixture/demo.mp4')
    p.add_argument('--out',type=Path,default=Path('runs/report/frames'))
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    app = QApplication([])
    win = Capture()
    win.logs = args.out/'logs'
    win.source.setText(args.source)
    win.weights.setText(args.weights)
    win.show()
    win.begin()
    win.worker.finished.connect(lambda:QTimer.singleShot(100,win.close))
    QTimer.singleShot(120000,win.close)
    app.exec()
    print(app.platformName(),win.count,win.status.text())
    assert win.count >= 3 and win.status.text()=='Завершено'
