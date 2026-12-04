"""Benchmark saved real embeddings; transfer to/from GPU included."""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from algo.cosine import CosineComputer
from algo.multiple_alignment import multiple_alignment
from protein_repr.protein_representation import ProteinRepresentation

torch.set_num_threads(4)
assert torch.cuda.is_available(), 'This verification requires a real GPU'
out = Path('/task/results/grpc_v1') / ('cosine-' + os.environ['SLURM_JOB_ID'])
out.mkdir(parents=True, exist_ok=True)
report = {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(),
          'cpu_threads': torch.get_num_threads(), 'tf32': torch.backends.cuda.matmul.allow_tf32,
          'transfer_included': True, 'cases': {}}
for case in ['esm15b-313860', 'cluster-312734']:
    path = Path('/task/results/grpc_v1') / case
    a, b = [torch.from_numpy(np.load(path/f'{i}-combined.npy')) for i in range(2)]
    computers = {d: CosineComputer(d) for d in ['cpu', 'cuda', 'auto']}
    outputs = {d: c(a,b) for d,c in computers.items()}
    torch.testing.assert_close(outputs['cpu'], outputs['cuda'], atol=2e-6, rtol=2e-5)
    mapping = {d: linear_sum_assignment(1-x.numpy())[1] for d,x in outputs.items()}
    assert np.array_equal(mapping['cpu'], mapping['cuda'])
    prots = [ProteinRepresentation(str(i), ['A']*len(x), [('A',j,'') for j in range(len(x))], x)
             for i,x in enumerate([a,b])]
    assert multiple_alignment(prots, device='cpu').align == multiple_alignment(prots, device='auto').align
    samples = {d: [] for d in computers}
    for _ in range(10):
        for c in computers.values(): c(a,b)
    rng = np.random.default_rng(42)
    for _ in range(100):
        for d in rng.permutation(list(computers)):
            start = time.perf_counter()
            computers[d](a,b)
            samples[d].append((time.perf_counter()-start)*1000)
    report['cases'][case] = {'shapes': [list(a.shape),list(b.shape)],
        'max_abs_error': (outputs['cpu']-outputs['cuda']).abs().max().item(),
        'assignment_identical': True, 'alignment_identical': True,
        'auto_used': sorted(computers['auto'].used_devices),
        'milliseconds': {d: {'median': float(np.median(v)), 'p95': float(np.percentile(v,95)),
                            'samples': v} for d,v in samples.items()}}
report['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
(out/'report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
