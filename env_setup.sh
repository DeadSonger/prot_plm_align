#!/bin/bash

pip install torch==2.7.0 -f https://data.pyg.org/whl/torch-2.7.0+cpu.html
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.7.0+cpu.html
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.7.0+cpu.html
conda install -c conda-forge rdkit
cd third_party/torchdrug
pip install -r requirements.txt
python setup.py install
cd ../../
pip install biopython mini3di
pip install jupyterlab

 
