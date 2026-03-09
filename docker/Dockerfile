FROM nvidia/cuda:12.2.2-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

# RUN apt-get update && add-apt-repository ppa:deadsnakes/ppa && apt-get update && apt-get install -y python3.10-full

RUN apt-get update && apt-get install -y --no-install-recommends wget bzip2 ca-certificates git

ENV MINICONDA_PATH=/opt/conda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh && \
    /bin/bash miniconda.sh -b -p ${MINICONDA_PATH} && \
    rm miniconda.sh

ENV PATH=${MINICONDA_PATH}/bin:$PATH
RUN conda init bash && \
    echo ". ${MINICONDA_PATH}/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate venv" >> ~/.bashrc

RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

COPY ./docker/environment.yml /environment.yml
RUN conda env create -f environment.yml

RUN echo "numpy==1.22.3" > constraints.txt

# При необходимости использовать torch с CUDA неоюходимо в данном файле и в environment.yml заменить
# версию torch-2.7.0+cpu на версию torch-2.7.0+cu128 или аналогичный с подходящей версией CUDA
RUN conda run -n venv pip install torch==2.7.0 -f https://data.pyg.org/whl/torch-2.7.0+cpu.html -c constraints.txt

RUN echo "torch==2.7.0" >> constraints.txt

RUN conda run -n venv pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cpu.html -c constraints.txt
RUN conda run -n venv pip install torch-cluster -f https://data.pyg.org/whl/torch-2.7.0+cpu.html -c constraints.txt

RUN git clone https://github.com/DeepGraphLearning/torchdrug.git
RUN cd torchdrug && conda run -n venv pip install -r requirements.txt -c ../constraints.txt
RUN cd torchdrug && conda run -n venv python setup.py install

RUN mkdir /task
WORKDIR /task

ENV XDG_CACHE_HOME=/root/.cache
ENV JUPYTER_ENABLE_LAB=yes

CMD ["conda", "run", "--no-capture-output", "-n", "venv", "python", "-m", "jupyter", "lab", "--allow-root", "--no-browser", "--port=8888", "--ip=0.0.0.0", "--ServerApp.token=pswd"]
# --ServerApp.token=pswd устанавливает фиксированный пароль для входа в Jupyter lab
# Необходимо заменить на свой, более безопасный
