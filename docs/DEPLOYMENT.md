# Развёртывание каталога, адаптеров и клиента

Команды выполняются из корня проекта в Linux или WSL. Каталог и адаптеры —
независимые процессы; выделенный кластер не требуется. На удалённую машину
переносится тот же код адаптера. Алгоритм сопоставления остаётся у клиента.

## Окружения

Python 3.10 или совместимая более новая версия; для полного модельного окружения
ориентироваться также на `docker/environment.yml`. Файлы requirements задают
диапазоны зависимостей, а не точную фиксацию воспроизводимого окружения.

```bash
python3 -m venv .venv-catalog
.venv-catalog/bin/python -m pip install -r requirements-coordinator.txt
python3 -m venv .venv-client
.venv-client/bin/python -m pip install -r requirements-client.txt
python3 -m venv .venv-adapter
.venv-adapter/bin/python -m pip install -r requirements-adapter.txt
```

Для GPU установить в окружении адаптера PyTorch, совместимый с драйвером и GPU.
Клиенту GPU необязательна; `multiple_alignment(..., device="cpu")` фиксирует CPU.
ESM-GearNet дополнительно требует RDKit, TorchDrug, его расширения и подмодуль
`src/third_party/esm_gearnet`; инициализация: `git submodule update --init --recursive`.
Сборки PyTorch и расширений подбирать под фактическую версию CUDA и GPU.
Сборка образа и загрузка весов могут быть длительными и не входят в smoke-тест.

SaProt: заранее установить веса в `SAPROT_MODEL_PATH`, Foldseek указать через
`FOLDSEEK_BINARY`. Модель загружается только из локального каталога.
Для воспроизведения использовать checkpoint SaProt_650M_AF2 ревизии
`d9b9ad00ef61c0990e611b2b43f2231c7de24b38`; загрузчик сам не проверяет совпадение
каталога с этой ревизией. Отпечаток фактически загруженных весов входит в Descriptor.
Веса, инструменты и результаты хранить вне Git.

## Локальный запуск

В каждом терминале задать:

```bash
export PYTHONPATH="$PWD/src"
export PLM_SOCKET_DIR="${XDG_RUNTIME_DIR:-/tmp}/plm-$UID"
mkdir -p "$PLM_SOCKET_DIR"
chmod 700 "$PLM_SOCKET_DIR"
```

Терминал 1 — каталог:

```bash
.venv-catalog/bin/python -m inference_service.coordinator   --listen "unix://$PLM_SOCKET_DIR/coordinator.sock"
```

Терминал 2 — адаптер малого ESM-2 (первый запуск загружает веса):

```bash
.venv-adapter/bin/python -m inference_service.adapter   --listen "unix://$PLM_SOCKET_DIR/esm.sock"   --advertise "unix://$PLM_SOCKET_DIR/esm.sock"   --coordinator "unix://$PLM_SOCKET_DIR/coordinator.sock"   --model esm2_t6_8M_UR50D --device cpu
```

Дождаться `ADAPTER_REGISTERED`. Для GPU заменить `--device cpu` на `cuda:0`.
Для второй модели запустить второй процесс с другим сокетом и именем модели.

Терминал 3 — клиент, выполнить через `.venv-client/bin/python`:

```python
from inference_service.client import EmbeddingClient
from protein_repr.pdb_reader import PdbData
from algo.multiple_alignment import multiple_alignment

# Заменить пути и цепи своими входными данными.
proteins = [PdbData("/path/to/first.pdb", "A"),
            PdbData("/path/to/second.pdb", "A")]
with EmbeddingClient() as client:
    adapters = client.resolve(["esm2_t6_8M_UR50D"])
    representations = client.representations(adapters, proteins)
    alignment = multiple_alignment(representations, device="cpu")
    print(alignment.align)
```

Контекстный менеджер закрывает каналы. Ctrl+C завершает сервис; после аварии
перед удалением оставшегося сокета убедиться, что его процесс завершён.

## Удалённые машины

В среде каталога задать `PLM_GRPC_TOKEN` и `PLM_REGISTRATION_TOKEN`; в среде
адаптера — тот же токен регистрации и `PLM_ADAPTER_TOKEN`; в среде клиента —
клиентский токен каталога и соответствующие токены адаптеров. Значения получать
из локального хранилища секретов, не включать в репозиторий или команды запуска.

```bash
# На машине каталога
.venv-catalog/bin/python -m inference_service.coordinator --listen 0.0.0.0:50051

# На машине адаптера; заменить имена хостов доступными сетевыми адресами
.venv-adapter/bin/python -m inference_service.adapter   --listen 0.0.0.0:50052 --advertise adapter-host:50052   --coordinator catalog-host:50051 --model esm2_t6_8M_UR50D --device cuda:0

# На клиентской машине
export PLM_GRPC_TARGET=catalog-host:50051
```

TCP работает без TLS и предназначен для защищённой сети или туннелей.
`--advertise` должен быть доступен клиенту. Через SSH нужны отдельные forwards
для каталога и каждого адаптера. Адрес адаптера из каталога сопоставляется
локальному туннелю явно:

```python
client = EmbeddingClient(
    target="localhost:15051",
    endpoint_overrides={"adapter-host:50052": "localhost:15052"},
)
# После использования: client.close()
```

Каталог не является прокси. Его доступности недостаточно для доступа к моделям.
Несколько адаптеров на одной GPU допустимы только при достаточной памяти;
блокировка действует внутри процесса, а не между процессами адаптеров.

## Планировщик Slurm и контейнеры

Те же команды CLI можно запускать из независимых batch jobs. Каталогу GPU не
нужна; адаптеру запрашивается GPU и память для выбранной модели. Например,
шаблон тела задания адаптера после настройки ресурсов и переменных окружения:

```bash
set -euo pipefail
: "${PROJECT_ROOT:?Set absolute checkout path}"
: "${ADAPTER_PYTHON:?Set absolute adapter Python path}"
: "${COORDINATOR:?Set reachable catalog endpoint}"
: "${ADVERTISE:?Set reachable adapter endpoint}"
: "${PORT:?Set listener port}"
: "${ADAPTER_MODEL:?Set model name}"
cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT/src"
srun "$ADAPTER_PYTHON" -m inference_service.adapter   --listen "0.0.0.0:$PORT" --advertise "$ADVERTISE"   --coordinator "$COORDINATOR" --model "$ADAPTER_MODEL" --device cuda:0
```

Раздел, квоты, время, число GPU и способ передачи секретов определяет оператор.
При контейнерном запуске смонтировать исходники, кэш весов и входные данные;
для локальных сокетов — каталог сокетов по одинаковому абсолютному пути.
Docker, Apptainer или Pyxis/Enroot являются способом запуска, не частью API.
Конфигурации площадок и персональные launchers хранить вне репозитория.

## Проверки без моделей

В отдельном тестовом окружении с `requirements-client.txt`:

```bash
PYTHONPATH=src python -m unittest algo.test_cosine inference_service.test_catalog -v
```

Проверяются косинусные матрицы, отказ CUDA, контракт, прямые вызовы, порядок
параллельных результатов, кэш, дедлайн, отмена и доступность каталога.
Это не проверка реального инференса или научного качества сопоставлений.
Дополнительные проверки подготовки SaProt:

```bash
PLM_TEST_DATA=/path/to/poc_saprot FOLDSEEK_BINARY=/path/to/foldseek   PYTHONPATH=src python -m unittest benchmarks.test_saprot_adapter -v
```

Нужны очищенные `1kvu.pdb` и `1vid.pdb` с длинами 338 и 213 соответственно.
При отсутствии данных/Foldseek набор пропускается, что не считается успешной
проверкой SaProt. Реальные `real_check`/`heavy_check` запускать отдельно, с явно
выделенными ресурсами и новым каталогом результатов.
