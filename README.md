## Сборка контейнера

Запуск из корневой директории проекта

```
sudo docker build -f docker/Dockerfile . --tag plm-proj-image
```

Основная часть контейнера собрать повторяемое окружение, которое легко можно воспроизвести локально и на вычислительных кластерах. Подробнее о контейнере смотреть в файле `docker/Dockerfile`.

## Запуск контейнера

```
sudo docker run -p 8888:8888 -v /home/deadsonger:/root -v /home/deadsonger/plm_proj/notebooks:/task/notebooks -v /home/deadsonger/plm_proj/src:/task/src -d -it plm-proj-image
```

- `-p 8888:8888` - прокидывание порта 8888 из контейнера на хост, что позволит погключиться к jupyter lab внутри контейнера
- `-v /home/deadsonger:/root` - в этой директории будет создана поддиректория .cache, в которой будут загружаться веса моделей для кеширования
- `-v /home/deadsonger/plm_proj/notebooks:/task/notebooks` - позволяет пробрасывать дируеторию с jupyter notebook внутрь контейнера, что позволяет сохранять изменения в ноутбуках.
- `-v /home/deadsonger/plm_proj/src:/task/src` - ппрокидывание исходных файлов проекта внутрь контейнера, что позволяет сохранять изменения файлов вне контейнера

После запуска контейнера указанным методом на порте 8888 запустится jupyter lab с ключем по умолчанию `pswd`. Подключиться к этому jupyter lab можно по ссылке:
```
http://<server_ip>:8888/lab?token=pswd
```
или, если контейнер запущен локально: 
```
http://localhost:8888/lab?token=pswd
```

Примеры работы с библиотекой расположены в jupyter notebook расположенном по пути `notebooks/examples.ipynb`