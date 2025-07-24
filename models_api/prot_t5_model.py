from typing import List, Tuple
import numpy as np
from protein_repr.pdb_reader import PdbData
from models_api.model_interface import ProteinEncoder

from transformers import T5Tokenizer, T5EncoderModel
import torch

class ProtT5Model(ProteinEncoder):
    def __init__(self):
        self._tokenizer = T5Tokenizer.from_pretrained("Rostlab/prot_t5_xl_uniref50", do_lower_case=False)
        self._model = T5EncoderModel.from_pretrained("Rostlab/prot_t5_xl_uniref50", output_hidden_states=True)
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = self._model.eval().to(self._device)

    @staticmethod
    def get_id() -> str:
        return "prot_t5"

    def transform(self, data: List[PdbData]) -> Tuple[List[str], List[np.ndarray]]:
        sequences_id = []
        values = []
        for prot in data:
            sequence = " ".join(['X'] * 10 + list(prot.get_sequence()) + ['X'] * 10)
            sequence = sequence.replace("U", "X").replace("Z", "X").replace("O", "X")
            ids = self._tokenizer.batch_encode_plus([sequence], add_special_tokens=True, padding="longest")
            input_ids = torch.tensor(ids['input_ids']).to(self._device)
            attention_mask = torch.tensor(ids['attention_mask']).to(self._device)

            with torch.no_grad():
                output = self._model(input_ids=input_ids,attention_mask=attention_mask)

            hidden_states = output.hidden_states[-16:]

            sequences_id.append(prot.get_id())
            values.append(torch.cat(hidden_states, dim=-1).cpu().data.numpy()[0, 10:(10+len(prot.get_sequence()))])

            torch.cuda.empty_cache()
        
        return sequences_id, values