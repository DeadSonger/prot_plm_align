"""Ready-to-align representations; inference lives in adapters; composition lives in the client."""
from typing import NamedTuple
import numpy as np

class ProteinRepresentation(NamedTuple):
    name: str
    residues: list[str]
    residues_ids: list[tuple[str, int, str]]
    vector: np.ndarray

class ProteinRepresentationFabric:
    def __init__(self, client, adapters):
        self.client = client
        self.adapters = list(adapters)

    def getProteinRepresentation(self, data):
        return self.client.representations(self.adapters, data)
