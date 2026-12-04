from typing import List, Tuple
import numpy as np
from protein_repr.pdb_reader import PdbData
from .model_interface import ProteinEncoder

from transformers import T5Tokenizer, T5EncoderModel
import torch

class ProstT5Model(ProteinEncoder):
    def __init__(self, device=None):
        self._tokenizer = T5Tokenizer.from_pretrained('Rostlab/ProstT5', do_lower_case=False)
        self._model = T5EncoderModel.from_pretrained("Rostlab/ProstT5", output_hidden_states=True)
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._model = self._model.eval().to(self._device)
        # self._tokenizer = self._tokenizer.to(self._device)
        # self._model.full() if self._device=='cpu' else self._model.half()

    @staticmethod
    def get_id() -> str:
        return "prost_t5"

    def transform(self, data: List[PdbData], batch_size=1) -> Tuple[List[str], List[np.ndarray]]:
        sequences_id = []
        values = []

        for i in range(0, len(data), batch_size):
            batch = []
            lens = []
            for prot in data[i:i+batch_size]:
                prot_tokens = prot.get_3di().lower()
                prepared_sequence = " ".join(list(prot_tokens))
                prepared_sequence =  "<fold2AA>" + " " + prepared_sequence
                batch.append(prepared_sequence)
                lens.append(len(prot_tokens))

            # __call__ вместо batch_encode_plus: последний удалён в transformers 5
            ids = self._tokenizer(batch, add_special_tokens=True, padding="longest", return_tensors='pt').to(self._device)

            with torch.no_grad():
                output = self._model(
                    ids.input_ids,
                    attention_mask=ids.attention_mask,
                    output_hidden_states=False
                )

            for j, (prot, prot_len) in enumerate(zip(data[i:i+batch_size], lens)):
                hidden_states = output.last_hidden_state[j,1:(1 + prot_len)].cpu()
                sequences_id.append(prot.get_id())
                values.append(hidden_states)


        return sequences_id, values
