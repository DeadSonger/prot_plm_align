from protein_repr.protein_representation import ProteinRepresentation

import numpy as np
import scipy.optimize

from typing import List, Tuple

def calc_dist_mat(arr1: List[np.ndarray], arr2: List[np.ndarray]) -> np.ndarray:
    N1 = len(arr1)
    N2 = len(arr2)
    
    dist_mat = np.zeros((N1, N2), dtype=np.float32)
    
    normed_a1 = []
    for a1 in arr1:
        normed_a1.append(a1 / (a1**2).sum()**0.5)
    
    normed_a2 = []
    for a2 in arr2:
        normed_a2.append(a2 / (a2**2).sum()**0.5)
    
    for i in range(N1):
        dist_mat[i, :] = np.sum(normed_a1[i]*normed_a2, axis=1)
    
    return dist_mat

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
        ret = np.zeros((len(self.align), self.protos[0].vector.shape[1]), dtype=np.float32)
        
        prot_max_index = 0
        for index, prot in enumerate(self.protos):
            if prot.vector.shape[0] > self.protos[prot_max_index].vector.shape[0]:
                prot_max_index = index

        for i, values in enumerate(self.align):
            ret[i] = np.mean([self.protos[k].vector[j] for k,j in values], axis=0)
        # ret /= (ret**2).sum(axis=-1, keepdims=True)**0.5
        return ret
    
    def align_with(self, other: 'ProteinAlignedGroup') -> 'ProteinAlignedGroup':
        pg1 = self
        pg2 = other
        
        if len(pg1.vector) > len(pg2.vector):
            pg1, pg2 = pg2, pg1

        dist_mat = 1 - calc_dist_mat(pg1.vector, pg2.vector)
        mapping = scipy.optimize.linear_sum_assignment(dist_mat)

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