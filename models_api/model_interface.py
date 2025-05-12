from typing import List
from abc import abstractmethod, ABC

from pdb_reader import ProtainData

class PdbToVectorTranslation(ABC):
    @abstractmethod
    def init():
        pass

    @abstractmethod
    def transform(data: List[ProtainData]):
        pass