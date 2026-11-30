# ToothGroupNetwork — Docker-образ для HF Jobs

Инференс **ToothGroupNetwork** (команда CGIP, 1-е место на
[MICCAI 2022 3D Teeth Scan Segmentation and Labeling Challenge](https://3dteethseg.grand-challenge.org/)).
Самодостаточный образ: код модели, CUDA-расширение `pointops` и веса уже внутри,
на вход подаётся скан, на выходе — разметка по FDI, раскрашенный PLY и отдельный
STL на каждый предсказанный зуб.

- Upstream: <https://github.com/limhoyeon/ToothGroupNetwork> (`challenge_branch`, коммит `f184332d`)
- Веса: **открыты**, публичная папка Google Drive из README —
  `ckpts(challenge).zip` (577 МБ, 12 чекпоинтов). Образ скачивает их при сборке,
  так что в рантайме сеть не нужна.
- Лицензия upstream не указана; код и веса принадлежат авторам (SNU CGLab).
  Перед коммерческим использованием уточните условия у авторов.

## Что внутри

| Компонент | Версия |
|---|---|
| OS | Ubuntu 20.04 |
| Python | 3.8 |
| PyTorch | 1.13.1+cu117 |
| CUDA runtime | 11.7.1 |
| pointops | из `external_libs/pointops` самого репозитория, собрано из исходников |
| open3d / trimesh | 0.17.0 / 4.4.9 |
| веса | `/app/tgn/ckpts/*.h5` (в образе) |

`pointops` в TGN лежит в репозитории, но его `.cpp` ещё включают удалённый
`THC/THC.h`, а `setup.py` жёстко прошивает `sm_61`/`sm_75`. Сборка патчит и то,
и другое (`scripts/patch_pointops.py`), поэтому архитектуры берутся из
`TORCH_CUDA_ARCH_LIST` (7.5 для T4, 8.0/8.6 для A100/A10G).

## Сборка и публикация

GitHub Actions по push в `main` (`.github/workflows/docker-publish.yml`) собирает
образ и публикует `ghcr.io/<owner>/toothgroupnetwork:{sha,main,latest}`.
Имя образа можно переопределить переменной репозитория `IMAGE_NAME`.

Локально (контекст — корень репозитория):

```bash
docker build -t toothgroupnetwork:latest .
```

Сборка качает 577 МБ весов и компилирует CUDA-расширение, это 10–20 минут.

## Запуск

```bash
# один скан (STL, PLY или OBJ)
docker run --gpus all -v "$PWD/data:/data" toothgroupnetwork:latest \
    --case /data/scan.stl --save_path /data/out

# папка со сканами
docker run --gpus all -v "$PWD/data:/data" toothgroupnetwork:latest \
    --case /data/scans --save_path /data/out

# ансамбль FinalModel (медленнее, 7 чекпоинтов)
docker run --gpus all ... toothgroupnetwork:latest --model final --case ...
```

HF Job (веса уже в образе):

```bash
export HF_TOKEN=$(cat ~/.cache/huggingface/token)
hf jobs run --name tgn-seg --flavor t4-small --timeout 2h \
    --secrets HF_TOKEN \
    --volume ./:/app/input:ro \
    --volume hf://buckets/<user>/<bucket>:/app/output \
    ghcr.io/<owner>/toothgroupnetwork:latest -- \
    /usr/local/bin/toothgroup-entrypoint --case /app/input --save_path /app/output/teeth
```

### Опции

| Флаг | Значение |
|---|---|
| `--case FILE\|DIR` | скан(ы): `.stl`, `.ply`, `.obj` |
| `--save_path DIR` | куда писать результат (по умолчанию `/data/teeth`) |
| `--model mid\|final` | `mid` = TestModel (быстро, по умолчанию), `final` = ансамбль |
| `--jaw auto\|upper\|lower` | челюсть; `auto` — по геометрии (нёбо закрывает дугу), затем по имени файла |
| `--up-axis auto\|x\|y\|z\|none` | какая ось скана соответствует направлению дуги (→ +Y) |
| `--flip-y` | зеркалит направление дуги (меняет нумерацию квадрантов) |
| `--no-split` | не писать STL по зубам |
| `--join-distance MM` | склеивать инстансы одного FDI, если они ближе этого (по умолчанию 1.5) |
| `--min-faces N` | отбрасывать куски зуба с меньшим числом граней (по умолчанию 150) |
| `--min-piece MM` | отбрасывать куски с диагональю bbox меньше этой (по умолчанию 3.0) |
| `--ckpt_dir DIR` | каталог с `*.h5` (должен быть `/app/tgn/ckpts`) |
| `selftest` | проверить образ: импорты, CUDA, ядро pointops, чекпоинты |

Переменные окружения: `CASE`, `SAVE_PATH`, `OUTPUT_DIR`, `MODEL`, `JAW`,
`UP_AXIS`, `FLIP_Y`, `SPLIT`, `CKPT_DIR`, `JOIN_DISTANCE`, `MIN_FACES`,
`MIN_PIECE`, `HF_UPLOAD_REPO`, `HF_UPLOAD_PATH`, `HF_TOKEN` (последние две
включают загрузку результата в HF dataset/bucket).

## Постобработка

Группировка и boundary-этап модели переразбивают зуб на несколько инстансов
одного FDI-класса, рядом с которыми остаются обломки в пару миллиметров.
Перед рендером `scripts/postprocess_labels.py` приводит предсказание в порядок:

- инстансы одного FDI, вершины которых ближе `--join-distance` мм, склеиваются в
  один зуб (это возвращает «один зуб — один инстанс»);
- куски меньше `--min-faces` граней или с диагональю bbox меньше `--min-piece` мм
  отбрасываются, а их вершины становятся десной (label 0, instance 0);
- в лог печатается, сколько кусков склеено/выброшено и какие классы остались.

Оба порога — физические размеры в миллиметрах входного скана, их можно менять
флагами. Постобработка правит и JSON, и STL, поэтому файлы согласованы.

## Результат

Для скана `<case>_upper`:

```
<save_path>/<case>_upper.json        # формат челленджа: jaw/labels/instances по вершинам
<save_path>/<case>_upper_mask.ply    # весь скан, вершины окрашены по FDI
<save_path>/<case>_upper_teeth/
    16_inst03.stl ...                # по одному STL на предсказанный зуб
    classes.txt                      # файл → faces / fdi / instance
```

`labels` — FDI-номер (11–18, 21–28 для верхней; 31–38, 41–48 для нижней, 0 = десна),
`instances` — номер зуба внутри скана (0 = десна).

## Подготовка входа

Upstream ждёт OBJ в раскладке `<input>/<case>/<case>_upper.obj`, причём:

- имя должно содержать ровно одно `_` перед `upper`/`lower` (иначе парсер jaw
  падает в чтение первой строки OBJ);
- **Y — направление дуги** (назад), X — поперёк дуги, Z — высота;
- все координаты нормализуются по Y-extent, поэтому пропорции должны быть в мм.

Челюсть при `--jaw auto` определяется по геометрии: у верхнего скана нёбо
закрывает область внутри дуги, у нижнего там пусто (`palate occupancy` в логе:
~1.0 против ~0.0). Имя файла используется только если дуга почти не замкнута и
тест не даёт ответа; расхождение с именем печатается в лог.

`scripts/prepare_input.py` делает это автоматически: склеивает дубликаты вершин
(STL приходит с 3× вершинами) и пишет OBJ. При `--up-axis auto` наименьший габарит
становится Z (высота), а направлением дуги (Y) выбирается та из двух оставшихся
осей, которая менее симметрична относительно своей середины: дуга симметрична
только поперёк (лево/право), поэтому ось «поперёк дуги» даёт симметричное
распределение координат, а ось «вдоль дуги» — нет. Слишком мелкий меш (<24k
вершин) подразбивается, потому что FPS в пайплайне не умеет апсемплинг.

## Ограничения

- Нужен GPU: код жёстко вызывает `.cuda()`, CPU-бэкенда нет.
- Ориентация: знак Y (перед/зад) из геометрии не выводится. Если после прогона
  квадранты зеркальны — повторите с `--flip-y`.
- `mid` — модель предварительного этапа челленджа, `final` — финальная (ансамбль
  из 7 чекпоинтов, заметно медленнее и не гарантированно точнее — так пишут авторы).
- Сканы челленджа имели ~24k+ вершин; на полном скане (100k вершин) инференс
  идёт дольше, но FPS всё равно сводит его к 24k.
