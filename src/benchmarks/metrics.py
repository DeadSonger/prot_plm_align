"""Метрики сравнения с эталоном.

recall    — доля пар остатков эталона, попавших в один столбец построенного сопоставления
            (как в статье: «процент правильно сопоставленных пар», SP-score orig -> aligned).
precision — доля пар построенного сопоставления, совпадающих с эталоном, среди пар, в которых
            оба остатка покрыты эталоном (эталоны RIPC/SISY описывают только структурное ядро).
При нескольких альтернативах эталона берётся лучшая по recall.
"""
from itertools import combinations
from typing import Dict, Iterable, List, Set, Tuple

Pair = Tuple[Tuple[int, int], Tuple[int, int]]


def column_pairs(columns: Iterable[Iterable[Tuple[int, int]]]) -> Set[Pair]:
    pairs = set()
    for col in columns:
        for a, b in combinations(sorted(set(col)), 2):
            if a[0] != b[0]:
                pairs.add((a, b))
    return pairs


def score(pred_columns: List[List[Tuple[int, int]]], references: List[List[List[Tuple[int, int]]]]) -> Dict:
    pred = column_pairs(pred_columns)
    best = None
    for alt in references:
        ref = column_pairs(alt)
        if not ref:
            continue
        covered = {r for p in ref for r in p}
        pred_core = {p for p in pred if p[0] in covered and p[1] in covered}
        hit = len(ref & pred)
        res = {'hits': hit, 'n_ref': len(ref), 'n_pred_core': len(pred_core),
               'recall': hit / len(ref),
               'precision': hit / len(pred_core) if pred_core else 0.0}
        if best is None or res['recall'] > best['recall']:
            best = res
    return best or {'hits': 0, 'n_ref': 0, 'n_pred_core': 0, 'recall': float('nan'), 'precision': float('nan')}
