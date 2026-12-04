"""Deterministic backend for transport/contract tests; no model dependencies."""
import time
import numpy as np
from .v1 import inference_pb2 as pb

class Backend:
    def __init__(self, name, device):
        self.name = name
        self.descriptor = pb.Descriptor(id=name, name=name, implementation='test-v1',
            weights='fixed-test-weights' if device == 'cpu' else device, layers=[1], dimension=2, required_inputs=['sequence'], max_batch=1)

    def encode(self, p):
        if self.name == 'slow': time.sleep(2)
        a = np.tile([3., 4.] if self.name != 'b' else [0., 2.], (len(p.residues), 1)).astype(np.float32)
        residues = list(p.residues)
        if p.id == 'zero': a[:] = 0
        if p.id == 'nan': a[0, 0] = np.nan
        if p.id == 'missing': a, residues = a[:-1], residues[:-1]
        if p.id == 'duplicate': residues[-1] = residues[0]
        if p.id == 'dimension': a = a[:, :1]
        if p.id == 'reverse':
            a[:, 0] = np.arange(len(p.residues)) + 1
            a, residues = a[::-1].copy(), residues[::-1]
        return a, residues, {}

def create(model, device): return Backend(model, device)
