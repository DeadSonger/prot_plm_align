from algo.pair_alignment import ProteinAlignedGroup, calc_dist_mat

from matplotlib import pyplot as plt
import numpy as np


def make_pair_align_plot(align: ProteinAlignedGroup):
    if len(align.protos) != 2:
        raise RuntimeError('align must be pairwise')

    font_size = 16
    font = {
        'weight': 'normal',
        'size': font_size,
    }

    repr_1 = align.protos[0]
    repr_2 = align.protos[1]

    x = []
    y = []
    for line in align.align:
        d = dict(line)
        if 0 in d and 1 in d:
            y.append(d[0])
            x.append(d[1])

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.xlim(0, repr_1.vector.shape[0])
    plt.ylim(0, repr_2.vector.shape[0])
    plt.xticks(fontsize=font_size)
    plt.yticks(fontsize=font_size)

    plt.xlabel(repr_1.name, font)
    plt.ylabel(repr_2.name, font)

    ax.scatter(x, y, s=8)

    return fig


def make_pair_distance_map(repr_1: ProteinAlignedGroup, repr_2: ProteinAlignedGroup):
    font_size = 16
    font = {
        'weight': 'normal',
        'size': font_size,
    }

    dist_map = calc_dist_mat(repr_1.vector, repr_2.vector).numpy()

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.xlim(0, repr_1.vector.shape[0])
    plt.ylim(0, repr_2.vector.shape[0])
    plt.xticks(fontsize=font_size)
    plt.yticks(fontsize=font_size)

    plt.xlabel(repr_1.name, font)
    plt.ylabel(repr_2.name, font)

    pos = ax.imshow(1 - dist_map, interpolation='none')
    plt.colorbar(pos, ax=ax, shrink=0.5)

    return fig