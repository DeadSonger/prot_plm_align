Исторический отчёт отдельного эксперимента. Описания старого RPC, точности передачи
и запуска не являются инструкциями текущего API. См. docs/DEPLOYMENT.md и
docs/INFERENCE_V1.md. Численные результаты ниже сохранены без изменений.

# Per-model L2 normalization before concatenation

Each residue vector from each component is divided by max(L2 norm, 1e-12) in float32, then blocks are concatenated. Zero rows stay zero. No fitted weights, PCA or smoothing.
The resulting cosine similarity is the equal-weight mean of component cosine similarities when all block norms exceed epsilon. Normalizing only after concatenation would not achieve this.
ProtT5's last 16 layers are one 16384-dimensional block. GearNet normalizes its four 4352-dimensional variants separately, not their internal sequence/structure halves.
Inference embeddings are reused from the float16 cache. Alignment uses the same algorithm and CPU settings; ESM-2 layer 33 is unchanged.
Raw results are preserved in results/<dataset>; normalized results are in results/l2/<dataset>.
For legacy PDB serialization keys, baseline_cache_map.json explicitly selects the original raw-run embedding arrays. This keeps geometry/preprocessing changes out of the normalization experiment. No inference or cache relabeling is allowed by this mapping.
Each raw/L2 comparison uses exactly the same successful case IDs. Baseline exclusions are retained explicitly. GearNet has fewer eligible cases, so its absolute means should not be ranked against other rows without matching cohorts.
Recall and core-restricted precision are macro averages in percent. Delta is in percentage points.
95% intervals: paired bootstrap over cases, 2000 resamples, seed 20261122. Descriptive only: cases may share proteins/families.

## ripc

| Combination | n | Raw recall | L2 recall | Delta (pp) | 95% interval | Raw precision | L2 precision | Improved / equal / worse |
|---|---:|---:|---:|---:|---|---:|---:|---|
| esm2_3b+prost_t5 | 23 | 85.42 | 88.55 | +3.13 | [-2.60, +9.57] | 99.25 | 95.05 | 6 / 11 / 6 |
| esm2_15b+prost_t5 | 23 | 78.51 | 88.90 | +10.39 | [+2.80, +18.91] | 95.13 | 94.98 | 10 / 9 / 4 |
| esm2_15b+prot_t5 | 23 | 77.34 | 81.19 | +3.84 | [-2.98, +10.21] | 92.91 | 99.62 | 11 / 8 / 4 |
| prot_t5+prost_t5 | 23 | 77.34 | 86.93 | +9.59 | [+1.79, +18.35] | 92.91 | 94.12 | 10 / 10 / 3 |
| esm2_650m+prost_t5 | 23 | 82.11 | 87.76 | +5.65 | [-0.27, +13.16] | 89.93 | 96.16 | 6 / 14 / 3 |
| esm_gearnet | 22 | 72.50 | 82.91 | +10.41 | [+4.99, +16.44] | 92.26 | 98.93 | 9 / 13 / 0 |

## sisy-pairwise

| Combination | n | Raw recall | L2 recall | Delta (pp) | 95% interval | Raw precision | L2 precision | Improved / equal / worse |
|---|---:|---:|---:|---:|---|---:|---:|---|
| esm2_3b+prost_t5 | 130 | 67.23 | 67.07 | -0.16 | [-2.69, +2.62] | 83.74 | 84.58 | 44 / 8 / 78 |
| esm2_15b+prost_t5 | 130 | 63.59 | 69.22 | +5.63 | [+3.07, +8.21] | 79.46 | 84.86 | 78 / 5 / 47 |
| esm2_15b+prot_t5 | 130 | 57.84 | 66.17 | +8.33 | [+6.40, +10.39] | 75.29 | 82.05 | 102 / 5 / 23 |
| prot_t5+prost_t5 | 130 | 57.81 | 64.78 | +6.97 | [+4.37, +9.75] | 75.56 | 82.85 | 86 / 8 / 36 |
| esm2_650m+prost_t5 | 130 | 61.26 | 62.98 | +1.73 | [+0.75, +2.69] | 82.26 | 82.78 | 69 / 23 / 38 |
| esm_gearnet | 123 | 67.49 | 71.74 | +4.25 | [+2.48, +6.40] | 83.24 | 86.39 | 68 / 23 / 32 |

## oxbench-pair

| Combination | n | Raw recall | L2 recall | Delta (pp) | 95% interval | Raw precision | L2 precision | Improved / equal / worse |
|---|---:|---:|---:|---:|---|---:|---:|---|
| esm2_3b+prost_t5 | 268 | 90.13 | 90.11 | -0.02 | [-0.97, +1.20] | 93.30 | 93.57 | 60 / 47 / 161 |
| esm2_15b+prost_t5 | 268 | 88.97 | 90.92 | +1.95 | [+1.05, +2.92] | 92.29 | 94.34 | 92 / 67 / 109 |
| esm2_15b+prot_t5 | 268 | 88.43 | 90.25 | +1.83 | [+1.08, +2.57] | 91.19 | 93.28 | 111 / 99 / 58 |
| prot_t5+prost_t5 | 268 | 88.42 | 89.89 | +1.46 | [+0.44, +2.61] | 91.18 | 93.26 | 89 / 54 / 125 |
| esm2_650m+prost_t5 | 268 | 89.84 | 89.42 | -0.42 | [-0.70, -0.13] | 93.48 | 93.04 | 47 / 99 / 122 |
| esm_gearnet | 262 | 91.72 | 92.46 | +0.74 | [+0.33, +1.27] | 94.46 | 95.24 | 61 / 154 / 47 |

## sisy-multiple

| Combination | n | Raw recall | L2 recall | Delta (pp) | 95% interval | Raw precision | L2 precision | Improved / equal / worse |
|---|---:|---:|---:|---:|---|---:|---:|---|
| esm2_3b+prost_t5 | 139 | 80.11 | 79.76 | -0.35 | [-2.05, +1.35] | 91.68 | 91.37 | 54 / 4 / 81 |
| esm2_15b+prost_t5 | 139 | 77.41 | 81.57 | +4.16 | [+1.96, +6.26] | 88.69 | 91.72 | 85 / 5 / 49 |
| esm2_15b+prot_t5 | 139 | 73.23 | 78.59 | +5.36 | [+4.16, +6.68] | 87.32 | 89.96 | 103 / 14 / 22 |
| prot_t5+prost_t5 | 139 | 73.23 | 77.33 | +4.10 | [+2.37, +5.85] | 87.33 | 90.08 | 83 / 2 / 54 |
| esm2_650m+prost_t5 | 139 | 76.14 | 76.79 | +0.65 | [-0.12, +1.32] | 90.35 | 89.98 | 74 / 17 / 48 |
| esm_gearnet | 106 | 78.50 | 81.32 | +2.81 | [+1.59, +4.20] | 90.02 | 91.31 | 64 / 22 / 20 |

## Common cohort across all six combinations

| Dataset | Common n | Combination | Raw recall | L2 recall |
|---|---:|---|---:|---:|
| ripc | 22 | esm2_3b+prost_t5 | 84.76 | 88.92 |
| ripc | 22 | esm2_15b+prost_t5 | 77.54 | 89.09 |
| ripc | 22 | esm2_15b+prot_t5 | 76.44 | 80.33 |
| ripc | 22 | prot_t5+prost_t5 | 76.44 | 87.98 |
| ripc | 22 | esm2_650m+prost_t5 | 82.12 | 88.98 |
| ripc | 22 | esm_gearnet | 72.50 | 82.91 |
| sisy-pairwise | 123 | esm2_3b+prost_t5 | 67.55 | 67.79 |
| sisy-pairwise | 123 | esm2_15b+prost_t5 | 63.49 | 69.76 |
| sisy-pairwise | 123 | esm2_15b+prot_t5 | 57.58 | 66.21 |
| sisy-pairwise | 123 | prot_t5+prost_t5 | 57.58 | 65.29 |
| sisy-pairwise | 123 | esm2_650m+prost_t5 | 61.55 | 63.46 |
| sisy-pairwise | 123 | esm_gearnet | 67.49 | 71.74 |
| oxbench-pair | 262 | esm2_3b+prost_t5 | 90.34 | 90.38 |
| oxbench-pair | 262 | esm2_15b+prost_t5 | 89.17 | 91.15 |
| oxbench-pair | 262 | esm2_15b+prot_t5 | 88.73 | 90.51 |
| oxbench-pair | 262 | prot_t5+prost_t5 | 88.73 | 90.15 |
| oxbench-pair | 262 | esm2_650m+prost_t5 | 90.15 | 89.73 |
| oxbench-pair | 262 | esm_gearnet | 91.72 | 92.46 |
| sisy-multiple | 106 | esm2_3b+prost_t5 | 80.24 | 79.91 |
| sisy-multiple | 106 | esm2_15b+prost_t5 | 77.26 | 81.58 |
| sisy-multiple | 106 | esm2_15b+prot_t5 | 73.81 | 78.54 |
| sisy-multiple | 106 | prot_t5+prost_t5 | 73.81 | 77.09 |
| sisy-multiple | 106 | esm2_650m+prost_t5 | 76.84 | 77.08 |
| sisy-multiple | 106 | esm_gearnet | 78.50 | 81.32 |
