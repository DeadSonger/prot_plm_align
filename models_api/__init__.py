from typing import List

from models_api.model_interface import ProteinEncoder
from models_api.esm_2_model import Esm2Model
from models_api.prot_t5_model import ProtT5Model
from models_api.prost_t5_model import ProstT5Model

def get_all_encoders_ids() -> List[str]:
    return [
        Esm2Model.get_id(),
        ProtT5Model.get_id(),
        ProstT5Model.get_id()
    ]

def get_encoder_model_from_id(id: str):
    return {
        Esm2Model.get_id(): Esm2Model,
        ProtT5Model.get_id(): ProtT5Model,
        ProstT5Model.get_id(): ProstT5Model
    }.get(id, None)