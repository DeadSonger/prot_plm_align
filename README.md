# prot_plm_align

Сопоставление белков по нейросетевым представлениям остатков и задаче о назначениях.
Поддерживаются ESM-2, ProtT5, ProstT5, ESM-GearNet и SaProt.

Приложение обнаруживает модели через каталог и обращается к адаптерам напрямую.
Клиент проверяет остатки, выполняет L2-нормализацию каждого модельного блока
и конкатенацию; парное и множественное сопоставление выполняются локально.
Каталог не пересылает матрицы и не требует GPU.

- [Развёртывание: локально, на удалённых машинах и в Slurm](docs/DEPLOYMENT.md)
- [Запуск Jupyter и учебный ноутбук](docs/NOTEBOOK.md)
- [Архитектура, RPC и Python API v1](docs/INFERENCE_V1.md)
- [Структура проекта и правила работы](AGENTS.md)
- [Protobuf-контракт](src/inference_service/v1/inference.proto)

Текущий API: `EmbeddingClient.resolve()` → `representations()` →
`multiple_alignment()`. Рабочий пример приведён в руководстве по развёртыванию.
Старые ноутбуки могут использовать удалённые EncoderModelParams и локальную
фабрику; перед запуском адаптировать их по инструкции v1.

Код использует Python 3.10+, сервисы рассчитаны на Linux/WSL. Зависимости
разделены на `requirements-coordinator.txt`, `requirements-adapter.txt` и
`requirements-client.txt`. Веса и экспериментальные данные в репозиторий не входят.

Исторические ноутбуки `notebooks/examples_outdated.ipynb` и
`notebooks/testing_outdated.ipynb` сохранены для справки и могут использовать
прежний API. Для текущей архитектуры используйте `catalog_direct_example.ipynb`.
