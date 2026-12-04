from protein_repr.protein_representation import ProteinRepresentation
from .pair_alignment import ProteinAlignedGroup, calc_dist_mat
from typing import List
import torch
import math


def multiple_alignment(proteins: List[ProteinRepresentation], device="auto") -> ProteinAlignedGroup:

    from .cosine import CosineComputer
    if not proteins:
        raise ValueError("At least one protein is required")
    computer = device if isinstance(device, CosineComputer) else CosineComputer(device)
    groups = [ProteinAlignedGroup(base=prot) for prot in proteins]

    while len(groups) != 1:
        vectors = []
        for g in groups:
            v = g.vector.mean(dim=0)
            vectors.append(v)
        groups_info = torch.stack(vectors)

        N = len(groups)

        dist_mat = 1 - calc_dist_mat(groups_info, groups_info, device=computer)

        for i in range(N):
            dist_mat[i, i] = math.inf

        idx = int(dist_mat.argmin())
        row = idx // N
        col = idx % N

        g1 = groups[row]
        g2 = groups[col]
        ng = g1.align_with(g2, device=computer)

        groups = [g for i, g in enumerate(groups) if i != row and i != col]
        groups.append(ng)

    return groups[0]
