"""Build the course report from training logs, held-out metrics and decoded video counts."""
import argparse
import csv
import json
from pathlib import Path


def report(folder):
    def read(name):
        return json.loads((folder/name).read_text(encoding="utf8"))

    stats = read("dataset_stats.json")
    with (folder/"history.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    best = max(rows, key=lambda row:float(row["map"]))
    test = read("test/metrics.json")
    videos = read("videos.json")
    config = read("config.json")
    lines = [
        "# Обучение двухголовой сети на подвыборке COCO 2017", "",
        "Общий ResNet-18 с инициализацией ImageNet, FPN, отдельные головы локализации и классификации. "
        "Обучались все слои. Готовая модель SSDLite в этом опыте не использовалась.", "",
        "## Разбиение", "",
        f"Из первых 2 ГиБ архива train2017 получено {stats['available']} полных изображений. "
        "После перемешивания с seed 42 сначала выделена валидация. "
        "Для обучения отобраны кадры с повышенной долей транспорта, сохранены и отрицательные примеры. "
        "Для теста использована отдельная случайная подвыборка val2017. "
        "Оценка относится только к этим данным и пяти категориям.", "",
        "| Выборка | Кадры | Отрицательные | Люди | Велосипеды | Авто | Автобусы | Грузовики | Crowd |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in ["train","val","test"]:
        r = stats[key]
        lines.append("| "+" | ".join(map(str,[key,r["images"],r["negative"],*r["classes"].values(),r["crowd_ignored"]]))+" |")
    lines.extend(["","Количество объектов в таблице исключает crowd. ID изображений не пересекаются.",
        "", "## Обучение", "",
        f"RTX 4060, {config['size']}×{config['size']}, batch {config['batch']}, AMP BF16, AdamW. "
        f"Начальный шаг {config['lr']} для FPN и головок, в десять раз меньше для ResNet-18. "
        f"За {len(rows)} эпох выбрана эпоха {best['epoch']} с лучшей валидационной mAP {float(best['map']):.2%}. "
        "Критерий выбора установлен до оценки на тесте.", "",
        "![Кривые потерь](loss.png)", "![mAP на валидации](map.png)", "",
        "## Независимый тест", "",
        "AP рассчитана при минимальном score 0,001. Для precision, recall и F1 порог 0,35 и IoU ≥ 0,5. "
        "Классификация оценивается только по парам, найденным без проверки категории.", "",
        "| Метрика | Значение |","|---|---:|"])
    for k in ["map","ap50","precision","recall","f1","accuracy","macro_f1","coverage",
              "ap_person","ap_bicycle","ap_car","ap_bus","ap_truck"]:
        v = test[k]
        lines.append(f"| {k} | "+(f"{v:.2%}" if v is not None and v>=0 else "нет данных")+" |")
    lines.extend(["",f"TP {test['tp']}, FP {test['fp']}, FN {test['fn']}.",
        "", "![Precision–Recall](test/pr.png)", "![Классификация](test/confusion_matrix.png)",
        "", "## Проверка на уличных роликах", "",
        "Числа показывают количество кадров хотя бы с одной детекцией данного типа. "
        "В одном кадре может быть несколько категорий. Разметки видео нет, поэтому эти числа не измеряют точность.", "",
        "| Файл | Кадры | С рамками | Люди | Велосипеды | Авто | Автобусы | Грузовики |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in videos:
        name = row["video"]
        lines.append(f"| [{name}]({name}/result.mp4) | "+" | ".join(map(str,list(row.values())[1:]))+" |")
    lines += ["","[Авторы и лицензии исходных роликов](../../samples/Sources.txt). "
              "К кадрам добавлены рамки, классы, оценки уверенности и FPS. Производные видео сохраняют лицензии оригиналов."]
    lines.extend(["","## Интерпретация", "",
        "Точность классификации относится только к сопоставленным рамкам. "
        "Она не отражает долю обнаруженных объектов. Детектор пропускает часть объектов и иногда выдаёт несколько рамок для одного автобуса. "
        "Числа в таблице интерфейса отражают количество предсказаний в кадре. По ним нельзя определить число уникальных участников движения.",
        "", "![Пример работы в Windows](gui/gui_3.png)", "",
        "Запуск интерфейса через coco_video.cmd. Веса для демонстрации — detector.pt. "
        "Для продолжения обучения — last.pt. Метрики и матрица ошибок в папке test."])
    (folder/"report.md").write_text("\n".join(lines),encoding="utf8")


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    report(Path("runs/traffic"))
