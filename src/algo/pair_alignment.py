from protein_repr.protein_representation import ProteinRepresentation

import numpy as np
import blosum
from Bio.SeqUtils import seq1
import scipy.optimize
import torch

from typing import List, Tuple

def calc_dist_mat(arr1, arr2):
    r1 = arr1 / arr1.norm(dim=1)[:, None]
    r2 = arr2 / arr2.norm(dim=1)[:, None]
    return torch.mm(r1, r2.transpose(0, 1))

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
    
    def align_with(self, other: 'ProteinAlignedGroup') -> 'ProteinAlignedGroup':
        pg1 = self
        pg2 = other
        
        if pg1.vector.shape[0] > pg2.vector.shape[0]:
            pg1, pg2 = pg2, pg1

        dist_mat = 1 - calc_dist_mat(pg1.vector, pg2.vector)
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