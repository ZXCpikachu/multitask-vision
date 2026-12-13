"""Collect the local synthetic validation evidence in runs/report."""
import argparse
import json
import platform
import shutil
import importlib.metadata as md
from pathlib import Path
import torch
from src.utils import dump, table, load


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def collect():
    root = Path('runs')
    out = root/'report'
    out.mkdir(exist_ok=True)
    env = dict(os=platform.platform(),cpu=platform.processor(),python=platform.python_version(),
               cuda=torch.version.cuda,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
               packages={d.name:d.version for d in md.distributions()})
    dump(out/'environment.json',env)
    stats = root/'fixture/dataset_stats.json'
    dump(out/'dataset_stats.json',dict(coco=dict(status='not_run'),
         synthetic=read(stats) if stats.exists() else dict(status='not_run')))
    rows = []
    metrics = []
    for key in ['smoke','overfit']:
        path = root/key
        if not (path/'test/metrics.json').exists():
            rows.append(dict(experiment=key,status='not_run'))
            continue
        r = read(path/'test/metrics.json')
        metrics.append(dict(dataset='synthetic',run=key,**r))
        rows.append(dict(experiment=key,status='completed',dataset='synthetic',**r))
        for filename in ['history.csv','config.json']:
            shutil.copyfile(path/filename,out/(key+'_'+filename))
    for k in range(1,7):
        rows.append(dict(experiment=f'E{k}',dataset='COCO' if k<6 else 'camera',status='not_run'))
    speed = read(out/'benchmark.json') if (out/'benchmark.json').exists() else []
    for r in speed:
        rows.append(dict(experiment='fixture_speed',status='completed',dataset='synthetic',**r))
    table(out/'experiments.csv',rows)
    table(out/'metrics.csv',metrics or [dict(status='not_run')])
    path = root/'overfit'
    for name in ['loss.png','map.png','test/confusion_matrix.png','test/pr.png',
                 'test/confusion_matrix.csv','test/pr.json','mapping.json']:
        if (path/name).exists():
            shutil.copyfile(path/name,out/Path(name).name)
    if (path/'best.pt').exists():
        model,state = load(path/'best.pt','cpu')
        with torch.no_grad():
            shapes = [[list(x.shape) for x in level] for level in model(torch.zeros(1,3,416,416))]
        summary = f'Parameters: {sum(p.numel() for p in model.parameters())}\nBest epoch: {state["epoch"]}\nShapes: {shapes}\n{model}'
        (out/'model_summary.txt').write_text(summary,encoding='utf8')
    for f,dest in [('tests.log','tests.log'),('commands-source.txt','commands.txt')]:
        if (root/f).exists():
            shutil.copyfile(root/f,out/dest)
    lines = ['# MultiTask Vision · протокол проверки программы','',
             '**Все измерения ниже получены на синтетических цветных прямоугольниках.** '
             'Имена классов условны. Изображения близки по содержанию, проверка не измеряет качество на реальных объектах.',
             '', '## Данные и качество','',
             'Разбиение 4/2/4, seed 42. Один пакет из четырёх кадров на эпоху, размер 416. '
             'В обоих запусках случайная инициализация. Выбор лучшей эпохи по validation mAP, при равенстве первая. '
             'Тестовые кадры содержат 15 объектов. AP рассчитана с порогом 0,001, остальные показатели с 0,35.',
             '', '| Запуск | mAP 50–95 | AP50 | TP | FP | FN | F1 детекции | Покрытие |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f"| {r['run']} | {r['map']:.5f} | {r['ap50']:.5f} | {r['tp']} | {r['fp']} | {r['fn']} | {r['f1']:.3f} | {r['coverage']:.2%} |")
    lines += ['', 'Smoke проверяет два шага оптимизации. Overfit проверяет запоминание четырёх примеров за 35 шагов. '
              'Графики и видео относятся к overfit. Для классификации в этом прогоне сопоставлена всего одна пара. '
              'Пустые поля accuracy и macro-F1 означают отсутствие сопоставлений.',
              '', '![Потери](loss.png)','![Валидация](map.png)','![PR](pr.png)','![Матрица](confusion_matrix.png)',
              '', '## Скорость','',
              'Один MP4 640×360, FP32, batch 1, одинаковые веса overfit. Первые 20 кадров пропущены при подсчёте, следующие 100 измерены. '
              'Замеры CUDA синхронизированы. Полный цикл включает чтение, подготовку, перенос, сеть, NMS и нанесение рамок. '
              'Отображение, запись MP4, FPS и JSONL исключены. FPS равен обратному среднему времени. '
              'Память отражает пик выделения PyTorch. Один прогон на конфигурацию, фоновая нагрузка не контролировалась.',
              '', '| Устройство | Размер | Сеть p50/p95, мс | Цикл p50/p95, мс | FPS сети | FPS цикла | VRAM, МиБ |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for r in speed:
        vram = round(r['peak_mib'],2) if r['peak_mib'] else '—'
        lines.append(f"| {r['device']} | {r['size']} | {r['inference_median_ms']:.2f} / {r['inference_p95_ms']:.2f} | {r['e2e_median_ms']:.2f} / {r['e2e_p95_ms']:.2f} | {r['inference_fps']:.2f} | {r['e2e_fps']:.2f} | {vram} |")
    lines += ['','![Скорость](benchmark.png)','![PySide6](frames/gui_3.png)',
              '', '## Ограничения и пропуски','',
              'E1–E5 с обученной на COCO базовой моделью имеют статус not_run. Данные в проекте отсутствовали, загрузка требует явного выбора. '
              'Нет весов COCO, сравнения λbox, ImageNet и качества по разрешениям, видео и снимков реальных сцен. '
              'E6 not_run, съёмка камеры при двух уровнях освещения не проводилась. MOT17 не использовался. Linux не проверялся.',
              '', 'Команды приведены в commands.txt, результаты pytest в tests.log, версии в environment.json.']
    expected = ['loss.png','map.png','pr.png','confusion_matrix.png','benchmark.png','frames/gui_3.png',
                'demo.mp4','model_summary.txt','commands.txt','metrics.csv','experiments.csv','dataset_stats.json',
                'environment.json','tests.log']
    lines += ['Отсутствующие файлы синтетического прогона — '+(', '.join(f for f in expected if not (out/f).exists()) or 'нет')+'.']
    (out/'report.md').write_text('\n'.join(lines),encoding='utf8')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    collect()
