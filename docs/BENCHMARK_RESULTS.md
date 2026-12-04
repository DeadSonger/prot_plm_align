Исторический отчёт отдельного эксперимента. Описания старого RPC, точности передачи
и запуска не являются инструкциями текущего API. См. docs/DEPLOYMENT.md и
docs/INFERENCE_V1.md. Численные результаты ниже сохранены без изменений.

# Domain alignment benchmark comparison

Recall and precision are macro averages over cases (percent).
Precision is restricted to residues covered by the reference; it is not full-alignment precision.
ESM-2 uses layer 33. ProtT5 concatenates its last 16 hidden layers (16384 dimensions).
The actual ESM-2 3B checkpoint has 2560 dimensions, unlike the 1280 shown in the article table.
OXBench values here are not directly comparable to the article averages over more than 30000 pairs.
Combinations concatenate raw embeddings without per-model normalization or reweighting.
Embeddings cross gRPC as float16 and are converted to float32 for local alignment.
SISY may contain merged chains and incomplete reference residue coverage.
SISY-multiple here means all 139 REFAL XML files, not just the 105 entries in families.lst.
RIPC here means the 23 reference pairs shipped in STRA_EVAL, not the 40-pair set described in the original paper.
OXBench-pair is the mref_pair subset, not all pairwise projections of OXBench.

ESM-GearNet uses the official dist, angle, dihedral and attr weights from https://zenodo.org/records/10034578; MD5 checks were verified locally and on the cluster.
Its four 4352-dimensional outputs are concatenated (17408 dimensions). The TorchDrug ESM-1b truncation limit is lifted for ESM-2 so the complete input graph and sequence remain aligned.

The additional 650M + ProstT5 control addresses the dimension mismatch in the article; it does not replace the true 3B run.

GearNet rejects structures without one CA node per residue. PDB parsing retries without RDKit proximity-bond inference when needed; coordinates remain unchanged. Non-A alternative conformers use the Bio.PDB-selected atoms with normalized flags and unchanged selected coordinates. Use Common recall to compare identical successful cases across models; full-cohort recall may use different case counts.

## ripc

Common successful cohort across compared methods: 22 cases.
Methods without successful results: none.
NW is excluded from the SISY-multiple common cohort because it supports pairs only.

| Method | Status | Success | Errors/skips | Recall | Pooled recall | Core precision | Common recall |
|---|---|---:|---:|---:|---:|---:|---:|
| esm2_3b | finished | 23 | 0 | 85.42 | 96.14 | 99.25 | 84.76 |
| esm2_15b | finished | 23 | 0 | 78.51 | 93.61 | 95.13 | 77.54 |
| prot_t5 | finished | 23 | 0 | 77.34 | 93.08 | 92.91 | 76.44 |
| prost_t5 | finished | 23 | 0 | 83.03 | 86.42 | 91.20 | 85.10 |
| esm2_3b+prost_t5 | finished | 23 | 0 | 85.42 | 96.14 | 99.25 | 84.76 |
| esm2_15b+prost_t5 | finished | 23 | 0 | 78.51 | 93.61 | 95.13 | 77.54 |
| prot_t5+prost_t5 | finished | 23 | 0 | 77.34 | 93.08 | 92.91 | 76.44 |
| esm_gearnet | finished | 22 | 1 | 72.50 | 94.40 | 92.26 | 72.50 |
| esm2_15b+prot_t5 | finished | 23 | 0 | 77.34 | 93.08 | 92.91 | 76.44 |
| esm2_650m | finished | 23 | 0 | 71.43 | 91.48 | 95.13 | 70.13 |
| esm2_650m+prost_t5 | finished | 23 | 0 | 82.11 | 93.21 | 89.93 | 82.12 |
| nw | finished | 23 | 0 | 35.34 | 71.90 | 47.02 | 36.94 |

### Paired differences from ProstT5

Paired bootstrap 95% intervals use 2000 case resamples, seed 20261122.
Intervals are descriptive: cases can share proteins and are not independent samples.

| Method | Matched cases | Recall difference (pp) | 95% interval |
|---|---:|---:|---:|
| esm2_3b | 23 | +2.40 | [-6.47, +12.01] |
| esm2_15b | 23 | -4.51 | [-15.78, +6.99] |
| prot_t5 | 23 | -5.68 | [-16.37, +4.81] |
| esm2_3b+prost_t5 | 23 | +2.40 | [-6.47, +12.01] |
| esm2_15b+prost_t5 | 23 | -4.51 | [-15.78, +6.99] |
| prot_t5+prost_t5 | 23 | -5.68 | [-16.37, +4.81] |
| esm_gearnet | 22 | -12.60 | [-24.88, -1.55] |
| esm2_15b+prot_t5 | 23 | -5.68 | [-16.37, +4.81] |
| esm2_650m | 23 | -11.60 | [-24.13, +0.93] |
| esm2_650m+prost_t5 | 23 | -0.91 | [-9.67, +7.20] |
| nw | 23 | -47.69 | [-65.37, -29.93] |

### RIPC classes (overlapping)

| Method | R | I | P | C |
|---|---:|---:|---:|---:|
| esm2_3b | 37.50 (n=1) | 85.32 (n=14) | 81.18 (n=10) | 95.00 (n=8) |
| esm2_15b | 0.00 (n=1) | 78.84 (n=14) | 70.20 (n=10) | 92.50 (n=8) |
| prot_t5 | 0.00 (n=1) | 75.55 (n=14) | 68.78 (n=10) | 87.81 (n=8) |
| prost_t5 | 12.50 (n=1) | 87.81 (n=14) | 77.40 (n=10) | 92.12 (n=8) |
| esm2_3b+prost_t5 | 37.50 (n=1) | 85.32 (n=14) | 81.18 (n=10) | 95.00 (n=8) |
| esm2_15b+prost_t5 | 0.00 (n=1) | 78.84 (n=14) | 70.20 (n=10) | 92.50 (n=8) |
| prot_t5+prost_t5 | 0.00 (n=1) | 75.55 (n=14) | 68.78 (n=10) | 87.81 (n=8) |
| esm_gearnet | 12.50 (n=1) | 67.41 (n=14) | 68.65 (n=9) | 83.12 (n=8) |
| esm2_15b+prot_t5 | 0.00 (n=1) | 75.55 (n=14) | 68.78 (n=10) | 87.81 (n=8) |
| esm2_650m | 12.50 (n=1) | 66.64 (n=14) | 65.05 (n=10) | 86.88 (n=8) |
| esm2_650m+prost_t5 | 0.00 (n=1) | 85.55 (n=14) | 74.95 (n=10) | 86.82 (n=8) |
| nw | 0.00 (n=1) | 16.72 (n=14) | 17.87 (n=10) | 80.62 (n=8) |

## sisy-pairwise

Common successful cohort across compared methods: 123 cases.
Methods without successful results: none.
NW is excluded from the SISY-multiple common cohort because it supports pairs only.

| Method | Status | Success | Errors/skips | Recall | Pooled recall | Core precision | Common recall |
|---|---|---:|---:|---:|---:|---:|---:|
| esm2_3b | finished | 130 | 0 | 67.23 | 72.88 | 83.74 | 67.55 |
| esm2_15b | finished | 130 | 0 | 63.36 | 68.68 | 79.27 | 63.23 |
| prot_t5 | finished | 130 | 0 | 57.81 | 64.37 | 75.56 | 57.58 |
| prost_t5 | finished | 130 | 0 | 60.86 | 66.73 | 79.72 | 61.60 |
| esm2_3b+prost_t5 | finished | 130 | 0 | 67.23 | 72.88 | 83.74 | 67.55 |
| esm2_15b+prost_t5 | finished | 130 | 0 | 63.59 | 68.90 | 79.46 | 63.49 |
| prot_t5+prost_t5 | finished | 130 | 0 | 57.81 | 64.37 | 75.56 | 57.58 |
| esm_gearnet | finished | 123 | 7 | 67.49 | 71.39 | 83.24 | 67.49 |
| esm2_15b+prot_t5 | finished | 130 | 0 | 57.84 | 64.39 | 75.29 | 57.58 |
| esm2_650m | finished | 130 | 0 | 44.61 | 51.80 | 68.25 | 43.99 |
| esm2_650m+prost_t5 | finished | 130 | 0 | 61.26 | 67.10 | 82.26 | 61.55 |
| nw | finished | 130 | 0 | 34.16 | 41.48 | 47.73 | 34.16 |

### Paired differences from ProstT5

Paired bootstrap 95% intervals use 2000 case resamples, seed 20261122.
Intervals are descriptive: cases can share proteins and are not independent samples.

| Method | Matched cases | Recall difference (pp) | 95% interval |
|---|---:|---:|---:|
| esm2_3b | 130 | +6.37 | [+2.90, +9.71] |
| esm2_15b | 130 | +2.50 | [-1.31, +6.00] |
| prot_t5 | 130 | -3.05 | [-6.47, +0.42] |
| esm2_3b+prost_t5 | 130 | +6.37 | [+2.90, +9.71] |
| esm2_15b+prost_t5 | 130 | +2.73 | [-1.06, +6.22] |
| prot_t5+prost_t5 | 130 | -3.05 | [-6.47, +0.42] |
| esm_gearnet | 123 | +5.89 | [+3.03, +8.70] |
| esm2_15b+prot_t5 | 130 | -3.02 | [-6.46, +0.44] |
| esm2_650m | 130 | -16.25 | [-19.55, -13.02] |
| esm2_650m+prost_t5 | 130 | +0.40 | [-1.51, +2.32] |
| nw | 130 | -26.70 | [-31.76, -21.20] |

## oxbench-pair

Common successful cohort across compared methods: 262 cases.
Methods without successful results: none.
NW is excluded from the SISY-multiple common cohort because it supports pairs only.

| Method | Status | Success | Errors/skips | Recall | Pooled recall | Core precision | Common recall |
|---|---|---:|---:|---:|---:|---:|---:|
| esm2_3b | finished | 268 | 5 | 90.11 | 90.80 | 93.28 | 90.34 |
| esm2_15b | finished | 268 | 5 | 88.91 | 89.47 | 92.22 | 89.11 |
| prot_t5 | finished | 268 | 5 | 88.42 | 88.75 | 91.18 | 88.73 |
| prost_t5 | finished | 268 | 5 | 87.44 | 88.01 | 90.99 | 87.83 |
| esm2_3b+prost_t5 | finished | 268 | 5 | 90.13 | 90.82 | 93.30 | 90.34 |
| esm2_15b+prost_t5 | finished | 268 | 5 | 88.97 | 89.55 | 92.29 | 89.17 |
| prot_t5+prost_t5 | finished | 268 | 5 | 88.42 | 88.75 | 91.18 | 88.73 |
| esm_gearnet | finished | 262 | 11 | 91.72 | 91.52 | 94.46 | 91.72 |
| esm2_15b+prot_t5 | finished | 268 | 5 | 88.43 | 88.75 | 91.19 | 88.73 |
| esm2_650m | finished | 268 | 5 | 85.35 | 86.43 | 88.64 | 85.77 |
| esm2_650m+prost_t5 | finished | 268 | 5 | 89.84 | 90.56 | 93.48 | 90.15 |
| nw | finished | 268 | 5 | 83.40 | 84.52 | 87.16 | 83.68 |

### Paired differences from ProstT5

Paired bootstrap 95% intervals use 2000 case resamples, seed 20261122.
Intervals are descriptive: cases can share proteins and are not independent samples.

| Method | Matched cases | Recall difference (pp) | 95% interval |
|---|---:|---:|---:|
| esm2_3b | 268 | +2.67 | [+1.30, +3.82] |
| esm2_15b | 268 | +1.47 | [+0.20, +2.56] |
| prot_t5 | 268 | +0.98 | [-0.30, +2.13] |
| esm2_3b+prost_t5 | 268 | +2.69 | [+1.30, +3.85] |
| esm2_15b+prost_t5 | 268 | +1.53 | [+0.28, +2.61] |
| prot_t5+prost_t5 | 268 | +0.98 | [-0.30, +2.13] |
| esm_gearnet | 262 | +3.89 | [+2.86, +4.75] |
| esm2_15b+prot_t5 | 268 | +0.99 | [-0.30, +2.13] |
| esm2_650m | 268 | -2.09 | [-3.73, -0.62] |
| esm2_650m+prost_t5 | 268 | +2.40 | [+1.77, +3.02] |
| nw | 268 | -4.04 | [-6.22, -2.01] |

## sisy-multiple

Common successful cohort across compared methods: 106 cases.
Methods without successful results: none.
NW is excluded from the SISY-multiple common cohort because it supports pairs only.

| Method | Status | Success | Errors/skips | Recall | Pooled recall | Core precision | Common recall |
|---|---|---:|---:|---:|---:|---:|---:|
| esm2_3b | finished | 139 | 0 | 80.10 | 86.12 | 91.68 | 80.23 |
| esm2_15b | finished | 139 | 0 | 77.19 | 84.76 | 88.62 | 77.00 |
| prot_t5 | finished | 139 | 0 | 73.23 | 76.55 | 87.33 | 73.81 |
| prost_t5 | finished | 139 | 0 | 73.21 | 79.05 | 86.83 | 72.87 |
| esm2_3b+prost_t5 | finished | 139 | 0 | 80.11 | 86.13 | 91.68 | 80.24 |
| esm2_15b+prost_t5 | finished | 139 | 0 | 77.41 | 84.85 | 88.69 | 77.26 |
| prot_t5+prost_t5 | finished | 139 | 0 | 73.23 | 76.55 | 87.33 | 73.81 |
| esm_gearnet | finished | 106 | 33 | 78.50 | 84.21 | 90.02 | 78.50 |
| esm2_15b+prot_t5 | finished | 139 | 0 | 73.23 | 77.02 | 87.32 | 73.81 |
| esm2_650m | finished | 139 | 0 | 62.93 | 61.56 | 83.47 | 64.40 |
| esm2_650m+prost_t5 | finished | 139 | 0 | 76.14 | 80.94 | 90.35 | 76.84 |
| nw | finished | 33 | 0 | 60.68 | 64.74 | 75.47 | -- |

### Paired differences from ProstT5

Paired bootstrap 95% intervals use 2000 case resamples, seed 20261122.
Intervals are descriptive: cases can share proteins and are not independent samples.

| Method | Matched cases | Recall difference (pp) | 95% interval |
|---|---:|---:|---:|
| esm2_3b | 139 | +6.89 | [+4.51, +9.33] |
| esm2_15b | 139 | +3.97 | [+1.12, +6.78] |
| prot_t5 | 139 | +0.02 | [-2.44, +2.62] |
| esm2_3b+prost_t5 | 139 | +6.90 | [+4.53, +9.34] |
| esm2_15b+prost_t5 | 139 | +4.20 | [+1.38, +6.99] |
| prot_t5+prost_t5 | 139 | +0.02 | [-2.44, +2.62] |
| esm_gearnet | 106 | +5.63 | [+2.98, +8.33] |
| esm2_15b+prot_t5 | 139 | +0.02 | [-2.43, +2.62] |
| esm2_650m | 139 | -10.28 | [-13.30, -6.93] |
| esm2_650m+prost_t5 | 139 | +2.93 | [+1.47, +4.63] |

## Embedding scale audit

Illustrative audit on the same two proteins of the first RIPC case; not a dataset-wide estimate.
| Protein | Model | Dimensions | Median residue norm | Finite |
|---|---|---:|---:|---|
| d1an9a1_A | esm2_t36_3B_UR50D | 2560 | 1194.64 | True |
| d1npxa1_A | esm2_t36_3B_UR50D | 2560 | 1169.41 | True |
| d1an9a1_A | prot_t5 | 16384 | 7967.20 | True |
| d1npxa1_A | prot_t5 | 16384 | 8073.89 | True |
| d1an9a1_A | prost_t5 | 1024 | 7.01 | True |
| d1npxa1_A | prost_t5 | 1024 | 6.79 | True |
| d1an9a1_A | esm2_t48_15B_UR50D | 5120 | 124.23 | True |
| d1npxa1_A | esm2_t48_15B_UR50D | 5120 | 125.60 | True |
| d1an9a1_A | esm2_t33_650M_UR50D | 1280 | 9.84 | True |
| d1npxa1_A | esm2_t33_650M_UR50D | 1280 | 9.73 | True |
| d1an9a1_A | esm_gearnet_dist | 4352 | 45.89 | True |
| d1npxa1_A | esm_gearnet_dist | 4352 | 47.20 | True |
| d1an9a1_A | esm_gearnet_angle | 4352 | 67.72 | True |
| d1npxa1_A | esm_gearnet_angle | 4352 | 67.83 | True |
| d1an9a1_A | esm_gearnet_dihedral | 4352 | 86.07 | True |
| d1npxa1_A | esm_gearnet_dihedral | 4352 | 117.93 | True |
| d1an9a1_A | esm_gearnet_attr | 4352 | 40.06 | True |
| d1npxa1_A | esm_gearnet_attr | 4352 | 40.68 | True |

Scaling one embedding block by a factor s multiplies its dot-product and squared-norm contributions by s squared.
The large scale difference can make the ProstT5 contribution negligible; a normalized concatenation would be a separate experiment.
