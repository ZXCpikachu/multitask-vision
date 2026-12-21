# MultiTask Vision

ВГТУ · Глубокое машинное обучение · тема 19. Программа определяет прямоугольники и классы объектов за один проход ResNet-18. Поддержаны файлы и камеры OpenCV.

## Собственная модель на COCO 2017

После установки зависимостей откройте **coco_video.cmd**. Обученные [веса для запуска](runs/traffic/detector.pt) уже в репозитории. Выбраны собственная модель и лондонский ролик. Для смены источника выберите другой файл или укажите индекс камеры. Порог демонстрации 0,35.

~~~bash
python gui.py --weights runs/traffic/detector.pt --source samples/London.mp4
~~~

[Отчёт COCO](runs/traffic/report.md) · [Метрики теста](runs/traffic/test/metrics.csv) · [Кривые обучения](runs/traffic/loss.png) · [Ночное видео с фильтром дублей](runs/clean/Cars/result.mp4)

На 500 отложенных изображениях AP50 составила 20,50%, mAP 0,50–0,95 — 7,59%. Для отчёта использовался порог 0,35 без дополнительной фильтрации при показе. В coco_video.cmd для просмотра установлен порог 0,45 с фильтром дублей.

Полные checkpoint best.pt и last.pt в runs/traffic и видео Tokyo/result.mp4 хранятся через Git LFS. Для их получения после клонирования выполните git lfs install и git lfs pull. Приложение использует обычный файл detector.pt.

Для воспроизведения подвыборки нужны около 3,2 ГБ трафика плюс место для распаковки. Запускайте в отдельном каталоге проекта, если уже есть другие манифесты data/coco. Для полной повторяемости разбиения сохраните train.json, val.json и test.json. Покадровые численные результаты на GPU могут немного отличаться.

~~~bash
python traffic_split.py --download
python train.py --config configs/traffic.yaml --run-dir runs/traffic
python finish_traffic.py
python traffic_report.py
~~~

Конфигурация traffic рассчитана на RTX 4060. Используется подготовка целей на CPU параллельно с предыдущим пакетом на GPU, BF16, скорость обучения бэкбона составляет 10% от основной. Результаты формируются в runs/traffic/report.md. Файл detector.pt служит для инференса, last.pt — для продолжения тренировки. Ранний отчёт runs/report относится только к синтетике.

## Быстрый старт после установки зависимостей

- **real_video.cmd** запускает SSDLite COCO на лондонской улице. Это отдельная готовая модель для сравнения.
- **demo.cmd** запускает собственную сеть на синтетическом ролике. Файл runs/demo.pt содержит веса для инференса без состояния оптимизатора.
- [Примеры видео и лицензии](samples/Sources.txt) · [Результаты проверки на улицах](runs/check_real) · [Отчёт](runs/report/report.md)

~~~bash
python gui.py --weights ssdlite --source samples/London.mp4
python gui.py --weights runs/demo.pt --source runs/fixture/demo.mp4
~~~

## Запуск на подготовленном компьютере

Откройте **demo.cmd** в F:\ml\multitask-vision. Нажмите «Старт». Уже выбраны синтетические веса и ролик с цветными прямоугольниками. Для предметной демонстрации потребуются веса COCO. Можно запустить и из PowerShell без активации окружения.

~~~powershell
Set-Location F:\ml\multitask-vision
$env:PATH = "F:\ml\.venv\Scripts;" + $env:PATH
$env:MPLCONFIGDIR = 'F:\ml\cache\mpl'
$env:TORCH_HOME = 'F:\ml\cache\torch'
$env:TEMP = $env:TMP = 'F:\ml\tools'
python gui.py --weights runs/demo.pt --source runs/fixture/demo.mp4
python -m pytest -q
~~~

## Чистая установка

На Windows 10/11 используйте Python 3.12 x64 и PowerShell. В Linux потребуются Python 3.12 с venv, графический сеанс для GUI и системные библиотеки OpenGL и Qt xcb. Выполняйте команды в корне проекта. Существующее локальное окружение F:\ml\.venv повторно создавать не требуется.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
~~~

Установите **одну** пару PyTorch и torchvision. Для RTX 4060 с совместимым драйвером NVIDIA проверен вариант cu128. В [селекторе PyTorch](https://pytorch.org/get-started/locally/) укажите ОС, Pip, Python и подходящий CUDA runtime или CPU. Для зафиксированных версий используйте [архив команд PyTorch](https://pytorch.org/get-started/previous-versions/).

~~~bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
~~~

Для машины без CUDA используйте эту команду вместо предыдущей.

~~~bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
~~~

Затем установите остальные пакеты и проверьте импорт.

~~~bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
python -m pytest -q
~~~

В режиме auto программа выбирает CUDA при доступности и CPU в остальных случаях. Для явного выбора задайте --device cpu или --device cuda. Каждая программа поддерживает --help. Полный состав проверенного окружения Windows записан в runs/report/versions.txt.

## Данные

Скачайте архивы [COCO 2017](https://cocodataset.org/#download) train images, val images и train/val annotations. Распакуйте в data/coco так, чтобы появились train2017, val2017 и annotations/instances_{train2017,val2017}.json. Либо явно добавьте --download к следующей команде. При этом загружаются полные архивы порядка 20 ГБ, для архивов и распаковки оставьте не менее 45 ГБ. Лимиты относятся к манифестам, JSON исходной разметки читается целиком в память.

~~~bash
python prepare_data.py --data-root data/coco --seed 42 --max-train 5000 --max-val 1000 --max-test 1000
~~~

Скрипт перемешивает все изображения с фиксированным seed, включая отрицательные, берёт непересекающиеся части train2017 для train/val, затем выборку val2017 для test. Сохраните три JSON и dataset_stats.json неизменными между опытами. Никаких лимитов числа объектов в кадре. COCO ID 1, 2, 3, 6, 8 переходят в 0…4 в порядке person, bicycle, car, bus, truck. Прочие категории считаются фоном. Центры внутри crowd выбранных категорий исключаются из objectness, обычная положительная рамка имеет приоритет. Невалидные размеры пропускаются. Числа обычных объектов, crowd и прочих аннотаций приведены раздельно.

## Обучение и оценка

~~~bash
python train.py --config configs/base.yaml --data-root data/coco --run-dir runs/base
python train.py --config configs/base.yaml --data-root data/coco --run-dir runs/base --resume runs/base/last.pt
python evaluate.py --weights runs/base/best.pt --data-root data/coco --split test --output runs/base/test
~~~

Параметры YAML переопределяются флагами --size, --batch, --epochs, --lr, --weight-decay, --workers, --seed, --patience, --clip, --obj, --box, --cls, --pretrained, --no-amp. Предобучение инициирует загрузку ImageNet-весов ResNet-18. При OOM начните новый запуск с --batch 2 или 1. Для resume задайте прежний каталог, исходные параметры и общее целевое число эпох. Загружайте только доверенные веса.

AdamW, StepLR (множитель 0,5 через каждые 7 эпох), AMP для обучения на CUDA, ограничение нормы градиента 5. Стандартный размер 416, batch 4, 20 эпох, patience 5. Лучшие веса выбираются по validation mAP. История содержит средние потери по пакетам и долю обычных GT без ячеек после разрешения конфликтов. Test используется только для итоговой оценки. Не меняйте параметры по его результатам.

### Запуск traffic_v2

[configs/traffic_v2.yaml](configs/traffic_v2.yaml) основана на traffic: размер 640, batch 4, 40 эпох, patience 10, линейный warmup 3 эпохи от 0,1 до 1, затем cosine до 0,01 к последней эпохе и EMA с decay 0,999. Валидация и веса `best.pt`/`last.pt` в поле `model` используют EMA; исходная модель и число обновлений EMA сохраняются в `raw_model` и `ema_updates` для точного resume. Команды запуска и продолжения:

~~~bash
python train.py --config configs/traffic_v2.yaml --data-root data/coco --run-dir runs/traffic_v2
python train.py --config configs/traffic_v2.yaml --data-root data/coco --run-dir runs/traffic_v2 --resume runs/traffic_v2/last.pt
~~~

При resume укажите тот же каталог, параметры расписания и EMA, а также общее целевое число эпох: для cosine горизонт входит в проверку совместимости. В `configs/base.yaml` по умолчанию заданы `scheduler: step`, `warmup_epochs: 0`, `ema_decay: 0.0`; старый StepLR без изменений и возможность увеличить число эпох при resume сохранены, EMA включается только при `ema_decay > 0`. Старые checkpoint без `raw_model`, `ema_updates` и новых полей конфигурации читаются как `step`/`0`/`0.0`.

Сеть вычисляет FPN P3–P5 с шагами 8, 16, 32. Вход RGB / 255 с нормализацией ImageNet, padding 114, случайные отражение и яркость только при обучении. Для ячеек внутри объекта берётся центральный квадрат радиуса 1,5 шага. Максимальное расстояние до стороны попадает в [0,64], (64,128] либо (128,∞) соответственно. Выигрывает меньшая площадь, при равенстве меньший ID. Регрессия положительна через softplus. Общая потеря равна focal(objectness) + 2·(1−GIoU) + CE класса. Focal с α=0,25 и γ=2 нормирована на max(1,Npos). CE и GIoU усредняются только по положительным.

Score равен sigmoid(objectness) × max softmax(classes). После обратного letterbox и clipping выполняются отбор до 1000 кандидатов и NMS по классам при IoU 0,5, до 100 результатов. Для COCO AP используется score 0,001. Значение AP −1 означает недоступную метрику. PR использует интерполяцию COCO при IoU 0,5. Для F1 порог 0,35, жадное сопоставление по убыванию score с лучшей свободной GT того же класса при IoU ≥ 0,5. Для crowd допускаются повторные попадания с долей перекрытия площади детекции ≥ 0,5. Для классификации выполняется отдельное сопоставление без фильтра класса. Coverage — доля сопоставленных обычных GT. Macro-F1 усредняется по классам, присутствующим в парах хотя бы с одной стороны. Матрица содержит истинные классы по строкам. Без пар accuracy и macro-F1 пусты.

## Краткое руководство оператора

~~~bash
python gui.py
python video.py --source 0 --weights runs/base/best.pt --device auto
python video.py --source demo.mp4 --weights runs/base/best.pt --device auto --output runs/video/result.mp4 --no-display --snapshots
~~~

1. Укажите файл best.pt и индекс камеры (обычно 0) или выберите MP4. Поле записи можно оставить пустым. Для записи выберите новый путь .mp4.
2. Выберите устройство и нажмите «Старт». Порог можно менять в процессе. Количество относится к текущему кадру. Идентификаторы людей между кадрами не отслеживаются.
3. «Стоп» завершает обработку после текущей операции чтения или вычисления. Файл завершается также по EOF. В окне OpenCV нажмите Q или Esc. При ошибке проверьте путь, соответствие весов архитектуре и доступность камеры.
4. В поле «Скорость видео» можно менять темп просмотра файла от 0,25× до 4× прямо во время работы. По умолчанию 1×. «Максимум» отключает ограничение. Скорость зависит от времени обработки каждого кадра. Камера и частота записи не изменяются. Чтение последовательное, GUI пропускает обновления при занятости окна. Видео сохраняется без звука с исходной частотой. FPS на кадре показывает время обработки без вывода. predictions.jsonl хранит frame_id с нуля и detections с bbox xyxy в исходных пикселях, class_id 0…4 и score. timing.jsonl содержит времена в мс. По умолчанию GUI использует runs/gui, CLI — runs/video. Повторный запуск перезаписывает эти журналы, для отдельных серий задавайте --logs.

## Эксперименты

~~~bash
python benchmark.py --source demo.mp4 --weights runs/base/best.pt --device auto --sizes 320 416 640
python experiments.py --run E1 E2 E3 E4 E5 --source demo.mp4
python experiments.py --run E6 --light normal --source 0
python experiments.py --run E6 --light low --source 0
~~~

У экспериментов свой каталог runs/coco. E1 обучает baseline со случайными весами. E2 меняет λbox на 1 и 4. E3 повторно использует random baseline и обучает ImageNet-вариант. E4 проверяет качество при изменении масштаба входа до 320/416/640 с тем же checkpoint E1. E5 сравнивает CPU и CUDA при 416, batch 1, 20 прогревочных и 100 измеряемых кадров одного файла. Укажите ролик длиной от 120 кадров. E6 запускайте отдельно при соответствующем освещении с разрешением на съёмку. Без GT количественное качество не вычисляется. Сводка в runs/coco/report.md, отдельные метрики и графики в подкаталогах. Для другой серии используйте новый --output.

## Что выполнено

[Фактические команды](runs/report/commands.txt) · [Протокол](runs/report/report.md) · [Видео](runs/report/demo.mp4) · [Снимок](runs/report/frames/gui_3.png) · [Материалы курсовой](COURSEWORK.md)

Проверены Windows, RTX 4060 и CPU. Для воспроизведения программной проверки сначала выполните python synthetic.py, затем команды обучения, оценки и запуска из commands.txt. Скрипт report.py собирает именно этот синтетический протокол. Smoke занимает два шага. Отдельная проверка запоминания четырёх изображений занимает 35 шагов. Обозначения объектов на этих роликах условны. В первоначальной синтетической проверке COCO, ImageNet, камера и Linux не использовались. Проверка на реальных данных оформлена отдельным запуском traffic.

## Сравнительный режим для настоящих видеозаписей

Запустите real_video.cmd и нажмите «Старт». В интерфейсе выберите SSDLite • COCO для готовой модели torchvision или «Своя сеть» для собственного checkpoint .pt. Пример CLI — python video.py --weights ssdlite --source samples/London.mp4 --logs runs/reference. Вход SSDLite 320×320, результат ограничен пятью категориями. Файл весов https://download.pytorch.org/models/ssdlite320_mobilenet_v3_large_coco-a79551df.pth сохранён в runs/ssdlite-coco.pth. Результаты этой модели нельзя приписывать собственной сети. Журналы GUI записываются отдельно в runs/gui_ssdlite.


### Фильтр дублей в видео

В интерфейсе перед стартом можно переключить «Убирать дубли рамок». Для транспорта учитываются перекрытие и вложенность внутри одного класса. Фильтр применяется перед подсчётом объектов, записью JSONL и отрисовкой. Для близких объектов возможны пропуски. Запуск coco_video.cmd использует порог 0,45. В CLI тот же режим включается флагами --threshold 0.45 --deduplicate. Базовые метрики COCO и ранее сохранённые результаты рассчитаны без дополнительного фильтра.

