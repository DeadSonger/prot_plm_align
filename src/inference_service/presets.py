"""Комбинации методов отображения из статьи (табл. 1, рис. 1–3).

Комбинация = конкатенация эмбеддингов остатков нескольких моделей.
Внимание: в табл. 1 статьи для «ESM2 3B» указана размерность 1280 (это ESM-2 650M),
а у esm2_t36_3B_UR50D скрытое представление 2560; benchmarks.run пишет фактическую размерность.
"""
from typing import Dict, List

ESM2_650M = 'esm2_t33_650M_UR50D'
ESM2_3B = 'esm2_t36_3B_UR50D'
ESM2_15B = 'esm2_t48_15B_UR50D'
GEARNET_ARTICLE = ['esm_gearnet_dist', 'esm_gearnet_angle', 'esm_gearnet_dihedral', 'esm_gearnet_attr']

PRESETS: Dict[str, List[str]] = {
    'saprot': ['saprot_650m_af2'],
    'esm2_3b': [ESM2_3B],
    'esm2_15b': [ESM2_15B],
    'prot_t5': ['prot_t5'],
    'prost_t5': ['prost_t5'],
    'esm2_3b+prost_t5': [ESM2_3B, 'prost_t5'],
    'esm2_15b+prost_t5': [ESM2_15B, 'prost_t5'],
    'esm2_15b+prot_t5': [ESM2_15B, 'prot_t5'],
    'prot_t5+prost_t5': ['prot_t5', 'prost_t5'],
    'esm_gearnet': GEARNET_ARTICLE,
    # для сверки размерностей табл. 1 и быстрых локальных проверок
    'esm2_650m': [ESM2_650M],
    'esm2_650m+prost_t5': [ESM2_650M, 'prost_t5'],
    'esm2_8m': ['esm2_t6_8M_UR50D'],
}

# Порядок, в котором стоит загружать модели на сервере (GearNet — последними).
ARTICLE_PRESETS = ['esm2_3b', 'esm2_15b', 'prot_t5', 'prost_t5', 'esm2_3b+prost_t5',
                   'esm2_15b+prost_t5', 'prot_t5+prost_t5', 'esm_gearnet']


def models_for(presets: List[str]) -> List[str]:
    seen = []
    for p in presets:
        for m in PRESETS[p]:
            if m not in seen:
                seen.append(m)
    return sorted(seen, key=lambda m: m.startswith('esm_gearnet_'))
