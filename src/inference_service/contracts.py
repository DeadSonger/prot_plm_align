"""Validation and portable little-endian float32 matrix serialization."""
import numpy as np
from .v1 import inference_pb2 as pb

def residue_key(r):
    return r.chain, r.number, r.insertion

def validate_protein(p):
    if not p.id or not p.sequence or len(p.sequence) != len(p.residues):
        raise ValueError('Protein requires id, sequence and one residue identifier per position')
    keys = [residue_key(r) for r in p.residues]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate residue identifiers')

def matrix_message(protein, array, **kwargs):
    a = np.asarray(array, dtype='<f4', order='C')
    if a.ndim != 2:
        raise ValueError('Expected a two-dimensional matrix')
    return pb.Embedding(id=protein.id, residues=protein.residues, rows=a.shape[0],
                        columns=a.shape[1], float32_data=a.tobytes(), **kwargs)

def read_matrix(message):
    if message.error:
        raise ValueError(message.error)
    if len(message.float32_data) != message.rows * message.columns * 4:
        raise ValueError('Invalid matrix payload length')
    return np.frombuffer(message.float32_data, dtype='<f4').reshape(message.rows, message.columns)

def align_matrix(message, protein, dimension):
    if message.id != protein.id or message.columns != dimension:
        raise ValueError('Adapter returned wrong protein id or dimension')
    a = read_matrix(message)
    keys = [residue_key(r) for r in message.residues]
    expected = [residue_key(r) for r in protein.residues]
    if len(keys) != a.shape[0] or len(set(keys)) != len(keys) or set(keys) != set(expected):
        raise ValueError('Adapter returned missing or duplicate residues')
    if not np.isfinite(a).all():
        raise ValueError('Adapter returned non-finite features')
    if keys == expected:
        return a.copy()
    positions = {k: i for i, k in enumerate(keys)}
    return a[[positions[k] for k in expected]]

def normalize(a):
    # Scaling avoids overflow while preserving max(norm, 1e-12) semantics.
    a = np.asarray(a, dtype=np.float32)
    scale = np.max(np.abs(a), axis=1, keepdims=True)
    scaled = a / np.maximum(scale, np.finfo(np.float32).tiny)
    norm = np.sqrt(np.sum(scaled * scaled, axis=1, keepdims=True))
    return scaled / np.maximum(norm, 1e-12 / np.maximum(scale, np.finfo(np.float32).tiny))
