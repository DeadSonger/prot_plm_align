from pathlib import Path
from typing import List

# from third_party.PeSTo.src.structure_io import read_pdb
from Bio.PDB.PDBParser import PDBParser
from Bio.SeqUtils import seq1
import mini3di
import numpy as np
import math

# rename_map = {
#     'ala': 'A',
#     'arg': 'R',
#     'asn': 'N',
#     'asp': 'D',
#     'asx': 'B',
#     'cys': 'C',
#     'glu': 'E',
#     'gln': 'Q',
#     'glx': 'Z',
#     'gly': 'G',
#     'his': 'H',
#     'ile': 'I',
#     'leu': 'L',
#     'lys': 'K',
#     'met': 'M',
#     'phe': 'F',
#     'pro': 'P',
#     'ser': 'S',
#     'thr': 'T',
#     'trp': 'W',
#     'tyr': 'Y',
#     'val': 'V',
#     'pca': 'X',
# }

# class ProtainData:
#     def __init__(self, filename):
#         self._filepath = Path(filename)
#         if not self._filepath.exists():
#             raise RuntimeError(f'no file by path \'{self._filepath.absolute()}\'')
#         self._raw_data = read_pdb(str(self._filepath))
        
#         mask = self._raw_data['het_flag'] == 'A'
#         for key in self._raw_data.keys():
#             self._raw_data[key] = self._raw_data[key][mask]
        
#         self._base_name = self._filepath.name

#     def get_structure(self):
#         return self._raw_data

#     # return list of (sequence_id, sequence_value)
#     def get_sequences(self) -> Iterable[Tuple[str, str]]:
#         result = []
#         for chain_id in set(self._raw_data['chain_name']):
#             mask = (self._raw_data['chain_name'] == chain_id) & (self._raw_data['het_flag'] == 'A')
#             resname = self._raw_data['resname'][mask]
#             resid = self._raw_data['resid'][mask]

#             mask = np.ndarray(resname.shape, dtype=bool)
#             mask[0] = True
#             mask[1:] = resid[1:] != resid[:-1]
            
#             seq = ''.join(rename_map[a.lower()] for a in resname[mask])
#             result.append((chain_id, seq))
#         return result

#     def get_res_ids(self) -> Iterable[Tuple[str, List[int]]]:
#         result = []
#         for chain_id in set(self._raw_data['chain_name']):
#             mask = (self._raw_data['chain_name'] == chain_id) & (self._raw_data['het_flag'] == 'A')
#             resname = self._raw_data['resname'][mask]
#             resid = self._raw_data['resid'][mask]

#             mask = np.ndarray(resname.shape, dtype=bool)
#             mask[0] = True
#             mask[1:] = resid[1:] != resid[:-1]

#             result.append((chain_id, resid[mask]))
#         return result
    
#     def get_res(self) -> Iterable[Tuple[str, List[int]]]:
#         result = []
#         for chain_id in set(self._raw_data['chain_name']):
#             mask = (self._raw_data['chain_name'] == chain_id) & (self._raw_data['het_flag'] == 'A')
#             resname = self._raw_data['resname'][mask]
#             resid = self._raw_data['resid'][mask]

#             mask = np.ndarray(resname.shape, dtype=bool)
#             mask[0] = True
#             mask[1:] = resid[1:] != resid[:-1]
                        
#             result.append((chain_id, resname[mask]))
#         return result

#     def get_id(self) -> str:
#         return self._base_name


res_id_filter = [ ' ', 'H_MSE' ]

class PdbData:
    def __init__(self, filename: str, chain_id: str):
        self._filepath = Path(filename)
        self._chain_id = chain_id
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
        return encoder.build_sequence(states)

    def get_structure(self):
        return self._struct

    def get_sequence(self) -> str:
        seq = seq1(''.join(
            residue.resname for residue in self._chain.get_residues() if residue.id[0] in res_id_filter))
        return seq
        

    def get_res_ids(self) -> List[int]:
        res_ids = [
            residue.id[1] for residue in self._chain.get_residues()
            if residue.id[0] in res_id_filter
        ]
        return res_ids
    
    def get_res(self) -> List[str]:
        res_names = [
            residue.resname for residue in self._chain.get_residues()
            if not residue.is_disordered() and residue.id[0] in res_id_filter
        ]
        return res_names

    def get_id(self) -> str:
        return self._struct.id + "_" + self._chain_id