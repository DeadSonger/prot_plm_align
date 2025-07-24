from Bio import PDB
from pathlib import Path

from algo.pair_alignment import ProteinAlignedGroup


class AlignValidation:
    def __init__ (self, file: Path):
        self._file = file

    def load_pdb_files(self, folder: Path):
        pass

    def sum_of_pairs_score(self, alignment: ProteinAlignedGroup) -> int:
        pass

    def total_colum_score(self, alignment: ProteinAlignedGroup) -> int:
        pass