"""Frozen SaProt AA+3Di residue embeddings, with strict residue correspondence.

Official checkpoint: westlake-repl/SaProt_650M_AF2 at REVISION.
Inputs are a single experimental PDB chain with observed canonical residues.
No pLDDT masking (experimental B-factors are not confidence scores), no truncation.
"""
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1
from .model_interface import ProteinEncoder

REVISION = 'd9b9ad00ef61c0990e611b2b43f2231c7de24b38'
MODEL_ID = 'saprot_650m_af2'
AA = set('ACDEFGHIKLMNPQRSTVWY')
THREEDI = set('acdefghiklmnpqrstvwy') | {'s'}


def structure_tokens(filename, foldseek, expected_sequence=None):
    """Reject ambiguity instead of silently dropping residues or chains."""
    structure = PDBParser(QUIET=True).get_structure('input', filename)
    models = list(structure)
    if len(models) != 1:
        raise ValueError('SaProt requires exactly one selected PDB model')
    chains = [c for c in models[0] if any(r.id[0] == ' ' for r in c)]
    if len(chains) != 1:
        raise ValueError('SaProt requires exactly one selected protein chain')
    residues = [r for r in chains[0] if r.id[0] == ' ']
    sequence = ''.join(seq1(r.resname) for r in residues)
    if not sequence or set(sequence) - AA:
        raise ValueError('SaProt adapter requires nonempty canonical amino acids')
    if any(any(atom not in r for atom in ('N','CA','C')) for r in residues):
        raise ValueError('Missing backbone atoms: select an explicit valid residue set')
    if expected_sequence is not None and sequence != expected_sequence:
        raise ValueError('PDB and requested sequence differ')
    with tempfile.TemporaryDirectory(prefix='saprot_foldseek_') as tmp:
        target = str(Path(tmp) / 'descriptor.tsv')
        subprocess.run([foldseek, 'structureto3didescriptor', '-v', '0',
                        '--threads', '1', '--chain-name-mode', '1', filename, target],
                       check=True, capture_output=True, text=True, timeout=120)
        rows = Path(target).read_text().splitlines()
    if len(rows) != 1:
        raise ValueError('Foldseek must return exactly one chain')
    _, aa, structural, *_ = rows[0].split('\t')
    structural = structural.lower()
    if aa != sequence or len(structural) != len(sequence):
        raise ValueError('Foldseek changed residue order, identity or count')
    if set(structural) - THREEDI:
        raise ValueError('Unexpected 3Di alphabet')
    return sequence, structural, ''.join(a+b for a,b in zip(sequence, structural))


class SaProtModel(ProteinEncoder):
    def __init__(self, device='cpu', model_path=None, foldseek=None):
        from transformers import EsmTokenizer, EsmModel
        self._device = torch.device(device)
        self._foldseek = foldseek or os.environ.get('FOLDSEEK_BINARY', '/cache/tools/foldseek/bin/foldseek')
        local = os.environ.get('SAPROT_MODEL_PATH', '/cache/saprot/SaProt_650M_AF2')
        model_path = model_path or local
        if not Path(model_path).is_dir():
            raise FileNotFoundError(f'Install the pinned SaProt checkpoint at {model_path}')
        self._tokenizer = EsmTokenizer.from_pretrained(model_path, local_files_only=True)
        self._model = EsmModel.from_pretrained(model_path, local_files_only=True,
                                              add_pooling_layer=False).float().eval().to(self._device)
        self._model.requires_grad_(False)
        self.last_profile = {}

    @staticmethod
    def get_id():
        return MODEL_ID

    def transform(self, data):
        ids, values = [], []
        for prot in data:
            started = time.perf_counter()
            seq, structural, combined = structure_tokens(
                prot.get_filename(), self._foldseek, prot.get_sequence())
            tokens = self._tokenizer(combined, return_tensors='pt', truncation=False)
            if tokens['input_ids'].shape[1] != len(seq)+2:
                raise ValueError('Expected one joint token per residue plus BOS/EOS')
            if (tokens['input_ids'] == self._tokenizer.unk_token_id).any():
                raise ValueError('Unknown joint AA+3Di token')
            if len(seq)+2 > self._model.config.max_position_embeddings:
                raise ValueError('Sequence exceeds configured limit; no silent truncation')
            inputs = {k:v.to(self._device) for k,v in tokens.items()}
            if self._device.type == 'cuda': torch.cuda.synchronize(self._device)
            prepared = time.perf_counter()
            with torch.inference_mode():
                hidden = self._model(**inputs).last_hidden_state[0,1:len(seq)+1]
            if self._device.type == 'cuda': torch.cuda.synchronize(self._device)
            inferred = time.perf_counter()
            value = hidden.detach().cpu()
            if value.shape != (len(seq),1280) or not torch.isfinite(value).all():
                raise ValueError('Invalid SaProt residue embedding')
            self.last_profile = {'preprocess_seconds': prepared-started,
                'forward_seconds': inferred-prepared,
                'device_to_host_seconds': time.perf_counter()-inferred,
                'sequence':seq, 'three_di':structural, 'layer':33,
                'parameter_dtype':str(next(self._model.parameters()).dtype),
                'revision':REVISION, 'masking':'none; experimental structure'}
            ids.append(prot.get_id()); values.append(value)
        return ids, values
