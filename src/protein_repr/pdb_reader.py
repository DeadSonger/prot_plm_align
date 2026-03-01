from pathlib import Path
from typing import List

from Bio.PDB.PDBParser import PDBParser
from Bio.SeqUtils import seq1
import mini3di
import numpy as np
import math

res_id_filter = [ ' ', 'H_MSE' ]

class PdbData:
    def __init__(self, filename: str, chain_id = None, start_index = 0, end_index = None):
        self._filepath = Path(filename)
        self._chain_id = chain_id
        self._start_index = start_index
        self._end_index = end_index
        if not self._filepath.exists():
            raise RuntimeError(f'no file by path \'{self._filepath.absolute()}\'')
        self._struct = PDBParser(QUIET=True).get_structure(self._filepath.stem, str(self._filepath))   
        
        if chain_id is None:
            self._chain = [*self._struct.get_chains()][0]
            self._chain_id = ''
        else:
            self._chain = None
            for chain in self._struct.get_chains():
                if chain.id == chain_id:
                    self._chain = chain
                    break
            
        if self._chain is None:
            raise RuntimeError(f'no chain with id \'{chain_id}\' in file \'{self._filepath.absolute()}\'')    
        
        self._base_name = self._filepath.name

    def get_filename(self) -> str:
        return str(self._filepath)

    def get_3di(self) -> str:
        encoder = mini3di.Encoder()

        size = 0
        for res in self._chain.get_residues():
            if res.id[0] not in res_id_filter: continue
            size += 1

        ca=np.ndarray((size, 3), dtype=np.float32)
        cb=np.ndarray((size, 3), dtype=np.float32)
        cb[:, :] = math.nan
        n=np.ndarray((size, 3), dtype=np.float32)
        c=np.ndarray((size, 3), dtype=np.float32)


        index = 0
        for res in self._chain.get_residues():
            if res.id[0] not in res_id_filter: continue

            for atom in res.get_atoms():
                p = atom.get_coord()
                if atom.id == 'CA':
                    ca[index] = p
                if atom.id == 'CB':
                    cb[index] = p
                if atom.id == 'N':
                    n[index] = p
                if atom.id == 'C':
                    c[index] = p

            index += 1

        states = encoder.encode_atoms(ca=ca, cb=cb, n=n, c=c)
        tokens = encoder.build_sequence(states)
        if self._end_index is None:
            return tokens[self._start_index:]
        else:
            return tokens[self._start_index:self._end_index+1]

    def get_structure(self):
        return self._struct

    def get_sequence(self) -> str:
        seq = seq1(''.join(
            residue.resname for residue in self._chain.get_residues() if residue.id[0] in res_id_filter))
        if self._end_index is None:
            return seq[self._start_index:]
        else:
            return seq[self._start_index:self._end_index+1]        

    def get_res_ids(self) -> List[int]:
        res_ids = [
            residue.id[1] for residue in self._chain.get_residues()
            if residue.id[0] in res_id_filter
        ]
        if self._end_index is None:
            return res_ids[self._start_index:]
        else:
            return res_ids[self._start_index:self._end_index+1]  
    
    def get_res(self) -> List[str]:
        res_names = [
            residue.resname for residue in self._chain.get_residues()
            if not residue.is_disordered() and residue.id[0] in res_id_filter
        ]
        if self._end_index is None:
            return res_names[self._start_index:]
        else:
            return res_names[self._start_index:self._end_index+1]  

    def get_id(self) -> str:
        return self._struct.id + "_" + self._chain_id