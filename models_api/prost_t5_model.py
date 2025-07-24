from typing import List, Tuple
import numpy as np
from protein_repr.pdb_reader import PdbData
from models_api.model_interface import ProteinEncoder

from transformers import T5Tokenizer, T5EncoderModel
import torch

class ProstT5Model(ProteinEncoder):
    def __init__(self):
        self._tokenizer = T5Tokenizer.from_pretrained('Rostlab/ProstT5', do_lower_case=False)
        self._model = T5EncoderModel.from_pretrained("Rostlab/ProstT5")
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = self._model.eval().to(self._device)
        # self._tokenizer = self._tokenizer.to(self._device)
        # self._model.full() if self._device=='cpu' else self._model.half()

    @staticmethod
    def get_id() -> str:
        return "prost_t5"

    def transform(self, data: List[PdbData]) -> Tuple[List[str], List[np.ndarray]]:
        sequences_id = []
        values = []
        for prot in data:
            prepared_sequence = " ".join(list(prot.get_3di().lower()))
            prepared_sequence =  "<fold2AA>" + " " + prepared_sequence
            ids = self._tokenizer.batch_encode_plus([prepared_sequence], add_special_tokens=True, padding="longest",return_tensors='pt').to(self._device)

            with torch.no_grad():
                output = self._model(
                    ids.input_ids, 
                    attention_mask=ids.attention_mask
                )

            hidden_states = output.last_hidden_state[0,1:(1 + len(prot.get_3di()))].cpu().data.numpy()
            sequences_id.append(prot.get_id())
            values.append(hidden_states)

            torch.cuda.empty_cache()
        
        return sequences_id, values