from typing import List

from .model_interface import ProteinEncoder
from .esm_2_model import Esm2Model
from .prot_t5_model import ProtT5Model
from .prost_t5_model import ProstT5Model
# from src.models_api.esm_gearnet_model import EsmGearnetModel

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