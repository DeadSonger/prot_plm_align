from typing import List
from protein_repr.pdb_reader import ProtainData
from models_api.model_interface import ProteinEncoder

import os
import sys

import tqdm

sys.path.append('third_party/PeSTo')

import torch
from third_party.PeSTo.src.data_encoding import encode_structure, encode_features, extract_topology
from third_party.PeSTo.src.dataset import collate_batch_features
from third_party.PeSTo.model.model import Model

save_path = "third_party/PeSTo/model/save/i_v4_1_2021-09-07_11-21"
model_filepath = os.path.join(save_path, 'model_ckpt.pt')
if save_path not in sys.path:
    sys.path.insert(0, save_path)
from config import config_model
from model import Model


class PestoModel(ProteinEncoder):
    def __init__(self):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = Model(config_model)
        self._model.load_state_dict(torch.load(model_filepath, map_location=torch.device("cpu")))
        self._model = self._model.eval().to(self._device)

    @staticmethod
    def get_id() -> str:
        return "pesto"

    def transform(self, data: List[ProtainData]):
        seq_id = []
        seq_z_val = []
        seq_val = []
        for prot in data:
            structure = prot.get_structure()
            X, M = encode_structure(structure)
            q = encode_features(structure)[0]
            ids_topk, _, _, _, _ = extract_topology(X, 64)
            X, ids_topk, q, M = collate_batch_features([[X, ids_topk, q, M]])
            z, emb = self._model(X.to(self._device), ids_topk.to(self._device), q.to(self._device), M.float().to(self._device))
            
            seq_z_val.append(z.cpu().data.numpy())
            seq_val.append(emb.cpu().data.numpy())
            seq_id.append(prot.get_id())

            del emb
            del z
            torch.cuda.empty_cache()

        return seq_id, seq_z_val, seq_val