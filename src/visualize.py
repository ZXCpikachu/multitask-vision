import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .utils import NAMES, dump, table


def finish(path):
    plt.tight_layout()
    plt.savefig(path,dpi=160)
    plt.close()


def history_plots(out, rows):
    epochs = [r['epoch'] for r in rows]
    fig, axes = plt.subplots(2,2,figsize=(9,6))
    for ax,key in zip(axes.flat,['loss','obj','box','cls']):
        for split in ['train','val']:
            ax.plot(epochs,[r[split+'_'+key] for r in rows],'.-',label=split)
        ax.set(title=key,xlabel='Эпоха')
        ax.legend()
    finish(out/'loss.png')
    plt.plot(epochs,[r['map'] for r in rows],'o-')
    plt.xlabel('Эпоха')
    plt.ylabel('Validation mAP@0.50:0.95')
    finish(out/'map.png')


def export(out, result, cm, curves):
    out.mkdir(parents=True,exist_ok=True)
    table(out/'metrics.csv',[result])
    dump(out/'metrics.json',result)
    dump(out/'pr.json',curves)
    np.savetxt(out/'confusion_matrix.csv',cm,fmt='%d',delimiter=',')
    plt.imshow(cm,cmap='Blues')
    for (i,j),v in np.ndenumerate(cm):
        plt.text(j,i,str(v),ha='center',va='center',color='white' if v > cm.max()/2 else 'black')
    plt.xticks(range(5),NAMES)
    plt.yticks(range(5),NAMES)
    plt.xlabel('Прогноз')
    plt.ylabel('Разметка')
    plt.title(f"Сопоставлено объектов: {cm.sum()}")
    finish(out/'confusion_matrix.png')
    for name,y in curves.items():
        plt.plot(np.linspace(0,1,len(y)),y,label=name)
    if curves:
        plt.legend()
    plt.xlabel('Recall')
    plt.ylabel('Interpolated precision, IoU=0.5')
    plt.ylim(-.02,1.02)
    finish(out/'pr.png')
