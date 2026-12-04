from protein_repr.protein_representation import ProteinRepresentation

import numpy as np
import scipy.optimize
import pandas
import torch

from typing import List, Tuple

from .cosine import CosineComputer

def calc_dist_mat(arr1, arr2, device="auto"):
    """Return cosine similarities on CPU (historical function name)."""
    computer = device if isinstance(device, CosineComputer) else CosineComputer(device)
    return computer(arr1, arr2)

class ProteinAlignedGroup:
    def __init__(self, base: ProteinRepresentation = None):
        if base is None:
            self.protos = []
            self.align = []
            return
        self.protos : List[ProteinRepresentation] = [base]
        self.align : List[List[Tuple[int, int]]] = [[(0, i)] for i in range(len(base.vector))]
        self.vector : np.ndarray = self._get_vector()

    def _get_vector(self) -> np.ndarray:
        ret = torch.zeros(
            (len(self.align), self.protos[0].vector.shape[1])
        )

        for i, values in enumerate(self.align):
            ret[i] = torch.mean(
                torch.stack(
                    [self.protos[k].vector[j] for k,j in values]
                ), dim=0)

        return ret

    def get_sub_align(self, reprs: List[ProteinRepresentation | str]) -> 'ProteinAlignedGroup':
        prot_indeces = []
        new_protos = []
        for repr in reprs:
            find_flag = False
            for index, proto in enumerate(self.protos):
                if (type(repr) is str and repr in proto.name) or proto == repr:
                    find_flag = True
                    prot_indeces.append(index)
                    new_protos.append(proto)
                    break
            if not find_flag:
                raise RuntimeError(f"can't find reperesentetion for {repr if type(repr) is str else repr.name}")

        new_align = []
        for line in self.align:
            new_line = []
            for prot_index, residue_index in line:
                try:
                    new_index = prot_indeces.index(prot_index)
                    new_line.append((new_index, residue_index))
                except:
                    pass
            if new_line:
                new_align.append(new_line)

        result = ProteinAlignedGroup()
        result.protos = new_protos
        result.align = new_align
        result.vector = result._get_vector()
        return result

    def align_with(self, other: 'ProteinAlignedGroup', device='auto') -> 'ProteinAlignedGroup':
        pg1 = self
        pg2 = other

        if pg1.vector.shape[0] > pg2.vector.shape[0]:
            pg1, pg2 = pg2, pg1

        dist_mat = 1 - calc_dist_mat(pg1.vector, pg2.vector, device=device)
        mapping = scipy.optimize.linear_sum_assignment(dist_mat.numpy())

        res = ProteinAlignedGroup()
        res.protos += pg1.protos
        res.protos += pg2.protos
        delta = len(pg1.protos)
        res.align = [[] for i in range(len(pg2.vector))]

        for i, j in enumerate(mapping[1]):
            res.align[j] += pg1.align[i]

        for i, value in enumerate(pg2.align):
            for idx, val in value:
                res.align[i].append((idx + delta, val))

        res.vector = res._get_vector()
        return res
