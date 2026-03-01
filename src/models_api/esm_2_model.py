from typing import List, Tuple
import numpy as np
from protein_repr.pdb_reader import PdbData
from .model_interface import ProteinEncoder

import torch

class Esm2Model(ProteinEncoder):
    def __init__(self, model_name):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model, self._alphabet = torch.hub.load("facebookresearch/esm:main", model_name)
        self._batch_converter = self._alphabet.get_batch_converter()
        self._model = self._model.eval().to(self._device)

    @staticmethod
    def get_id() -> str:
        return "esm2"

    def transform(self, data: List[PdbData], batch_size=1) -> Tuple[List[str], List[np.ndarray]]:
        seqs_id = []
        seqs_val = []

        for i in range(0, len(data), batch_size):
            batch = []
            lens = []
            for prot in data[i:i+batch_size]:
                prot_seq = prot.get_sequence()
                batch.append((prot.get_id(), prot_seq))
                lens.append(len(prot_seq))

            batch_labels, batch_strs, batch_tokens = self._batch_converter(batch)
            batch_lens = (batch_tokens != self._alphabet.padding_idx).sum(1)

            with torch.no_grad():
                results = self._model(batch_tokens.to(self._device), repr_layers=[33], return_contacts=True)
            token_representations = results["representations"][33]

            for j, tokens_len in enumerate(batch_lens):
                seqs_id.append(data[i + j].get_id())
                seqs_val.append(token_representations[j, 1 : tokens_len - 1].cpu())
            
            torch.cuda.empty_cache()

        return seqs_id, seqs_val

