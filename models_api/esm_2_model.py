from typing import List, Tuple
import numpy as np
from protein_repr.pdb_reader import PdbData
from models_api.model_interface import ProteinEncoder

import torch

class Esm2Model(ProteinEncoder):
    def __init__(self):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model, self._alphabet = torch.hub.load("facebookresearch/esm:main", "esm2_t48_15B_UR50D")
        self._batch_converter = self._alphabet.get_batch_converter()
        self._model = self._model.eval().to(self._device)

    @staticmethod
    def get_id() -> str:
        return "esm2"

    def transform(self, data: List[PdbData]) -> Tuple[List[str], List[np.ndarray]]:
        seqs_id = []
        seqs_val = []

        for prot in data:

            batch_labels, batch_strs, batch_tokens = self._batch_converter([(prot.get_id(), prot.get_sequence())])
            batch_lens = (batch_tokens != self._alphabet.padding_idx).sum(1)

            with torch.no_grad():
                results = self._model(batch_tokens.to(self._device), repr_layers=[33], return_contacts=True)
            token_representations = results["representations"][33]

            for i, tokens_len in enumerate(batch_lens):
                seqs_id.append(prot.get_id())
                seqs_val.append(token_representations[i, 1 : tokens_len - 1].cpu().data.numpy())
            torch.cuda.empty_cache()

        return seqs_id, seqs_val

