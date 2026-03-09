from pathlib import Path
from typing import List
import re
from Bio.PDB import PDBParser
from Bio.PDB.PDBIO import PDBIO
from Bio.PDB.PDBList import PDBList


_pdb_parser = PDBParser()
_pdb_io = PDBIO()

def split_pdb(file: str, save_to: str):
    file_path = Path(file)
    file_name = file_path.name
    print(file_name)
    match = re.match(r'pdb([\w\d]{4}).ent', file_name)
    if not match:
        raise RuntimeError(f'wrong pdb format name: {file_name}')
    pdb_id = match.groups()[0]
    structure = _pdb_parser.get_structure(pdb_id, file)
    pdb_chains = structure.get_chains()
    for chain in pdb_chains:
        _pdb_io.set_structure(chain)
        _pdb_io.save(f'{save_to}/{pdb_id}_{chain.id}.pdb')


def load_and_split_pdb(pdbs_id: List[str], result_path: str):
    pdb_list = PDBList()
    pdb_list.download_pdb_files(pdbs_id, pdir='/tmp', file_format='pdb')
    for pdb_id in pdbs_id:
        path = f'/tmp/pdb{pdb_id}.ent'
        split_pdb(path, result_path)
