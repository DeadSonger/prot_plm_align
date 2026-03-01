from typing import List, Tuple
import numpy as np
from abc import abstractmethod, ABC

from protein_repr.pdb_reader import PdbData

class ProteinEncoder(ABC):
    @staticmethod
    @abstractmethod
    def get_id() -> str:
        pass

    @abstractmethod
    def transform(data: List[PdbData]) -> Tuple[List[str], List[np.ndarray]]:
        pass