from protein_repr.protein_representation import ProteinRepresentation
from algo.pair_alignment import ProteinAlignedGroup, calc_dist_mat
from typing import List
import math


def multiple_alignment(proteins: List[ProteinRepresentation]) -> ProteinAlignedGroup:

    groups = [ProteinAlignedGroup(base=prot) for prot in proteins]

    while len(groups) != 1:
        groups_info = []
        for g in groups:
            v = g.vector.mean(axis=0)
            v /= (v**2).sum(-1)**0.5
            groups_info.append(v)
        N = len(groups_info)

        dist_mat = 1 - calc_dist_mat(groups_info, groups_info)
        
        for i in range(N):
            dist_mat[i, i] = math.inf
        
        idx = dist_mat.argmin()
        row = idx // N
        col = idx % N
        
        g1 = groups[row]
        g2 = groups[col]
        ng = g1.align_with(g2)

        groups = [g for i, g in enumerate(groups) if i != row and i != col]
        groups.append(ng)

    return groups[0]