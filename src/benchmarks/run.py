"""Прогон алгоритма на наборах выровненных доменов.

Клиент обнаруживает адаптеры через каталог и собирает L2-комбинации (docs/INFERENCE_V1.md),
сопоставление и метрики — локально.

    cd src
    ../.venv/bin/python -m benchmarks.run --dataset ripc --methods esm2_3b,prost_t5,esm2_3b+prost_t5,nw
    ../.venv/bin/python -m benchmarks.run --dataset oxbench-pair --methods all --limit 50

Методы: имена пресетов из inference_service/presets.py, `all` (все пресеты статьи) и
базовая линия `nw` — глобальное выравнивание Нидлмана–Вунша (BLOSUM62), только для пар.
Результаты: results/<dataset>/<method>.jsonl (по кейсу) и results/<dataset>/summary.csv.
Повторный запуск дописывает только непосчитанные кейсы.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

from .datasets import DATASETS, PROJECT_DIR, Case
from .metrics import score


def _nw_columns(prots) -> List[List]:
    from Bio.Align import PairwiseAligner, substitution_matrices
    al = PairwiseAligner(mode='global', substitution_matrix=substitution_matrices.load('BLOSUM62'),
                         open_gap_score=-10, extend_gap_score=-0.5)
    s1, s2 = (p.get_sequence().replace('*', 'X') for p in prots)
    a = al.align(s1, s2)[0]
    cols = []
    for (b1, e1), (b2, e2) in zip(*a.aligned):
        cols += [[(0, int(b1 + d)), (1, int(b2 + d))] for d in range(int(e1 - b1))]
    return cols


class Runner:
    def __init__(self, target=None, normalization='row-l2', alignment_device='auto'):
        from inference_service.client import EmbeddingClient
        if normalization != 'row-l2':
            raise ValueError('Only client-side per-block L2 is supported')
        self._client = EmbeddingClient(target)
        self._resolved = {}
        self.alignment_device = alignment_device

    def align(self, method: str, prots) -> Dict:
        if method == 'nw':
            if len(prots) != 2:
                raise ValueError('nw — только для пар')
            return {'columns': _nw_columns(prots), 'dim': 0}

        from algo.multiple_alignment import multiple_alignment
        from inference_service.presets import PRESETS
        if method not in self._resolved:
            self._resolved[method] = self._client.resolve(PRESETS[method])
        reprs = self._client.representations(self._resolved[method], prots)
        if len(reprs) != len(prots):
            raise RuntimeError('не для всех белков получены представления')
        from algo.cosine import CosineComputer
        computer = CosineComputer(self.alignment_device)
        group = multiple_alignment(reprs, device=computer)
        member = {id(r): k for k, r in enumerate(reprs)}
        cols = [[(member[id(group.protos[p])], i) for p, i in col] for col in group.align]
        return {'columns': cols, 'dim': int(reprs[0].vector.shape[1]), 'cosine_devices': sorted(computer.used_devices)}


def _done(path: Path) -> set:
    """Посчитанные кейсы; записи с ошибками удаляются, чтобы пересчитать их."""
    if not path.exists():
        return set()
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ok = [r for r in recs if 'error' not in r]
    if len(ok) != len(recs):
        path.write_text(''.join(json.dumps(r) + '\n' for r in ok))
    return {r['name'] for r in ok}


def summarize(out_dir: Path) -> List[Dict]:
    rows = []
    for f in sorted(out_dir.glob('*.jsonl')):
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        ok = [r for r in recs if 'recall' in r and not math.isnan(r['recall'])]
        if not ok:
            continue
        hits, nref = sum(r['hits'] for r in ok), sum(r['n_ref'] for r in ok)
        rows.append({
            'method': f.stem, 'cases': len(ok), 'failed': len(recs) - len(ok),
            'mean_recall': round(100 * sum(r['recall'] for r in ok) / len(ok), 2),
            'pooled_recall': round(100 * hits / nref, 2) if nref else float('nan'),
            'mean_precision': round(100 * sum(r['precision'] for r in ok) / len(ok), 2),
            'dim': ok[0].get('dim', ''),
        })
    if rows:
        with open(out_dir / 'summary.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def main(argv=None):
    from inference_service.presets import ARTICLE_PRESETS, PRESETS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=sorted(DATASETS))
    ap.add_argument('--methods', default='all')
    ap.add_argument('--limit', type=int, default=None, help='первые N кейсов набора')
    ap.add_argument('--names', default=None, help='только эти кейсы (через запятую)')
    ap.add_argument('--target', default=None, help='unix:///path.sock or host:port coordinator')
    ap.add_argument('--out', default=None)
    ap.add_argument('--alignment-device', default='auto', help='auto, cpu or cuda[:index]; SciPy assignment stays on CPU')
    ap.add_argument('--normalization', choices=['row-l2'], default='row-l2')
    ap.add_argument('--reference-results', type=Path, default=None, help='Retain exclusions from baseline results')
    a = ap.parse_args(argv)

    methods = []
    for m in a.methods.split(','):
        methods += ARTICLE_PRESETS if m == 'all' else [m]
    for m in methods:
        if m != 'nw' and m not in PRESETS:
            ap.error(f'неизвестный метод {m}; есть: nw, all, {", ".join(PRESETS)}')

    names = set(a.names.split(',')) if a.names else None
    cases: List[Case] = []
    for c in DATASETS[a.dataset]():
        if names and c.name not in names:
            continue
        cases.append(c)
        if a.limit and len(cases) >= a.limit:
            break
    skipped = [c for c in cases if 'skip' in c.meta]
    print(f'{a.dataset}: {len(cases)} кейсов, пропущено при загрузке {len(skipped)}', flush=True)
    for c in skipped[:10]:
        print(f'  skip {c.name}: {c.meta["skip"]}')

    output_root = Path(a.out) if a.out else PROJECT_DIR / 'results' / 'catalog_direct_v1'
    protected = [(PROJECT_DIR/'results').resolve(), (PROJECT_DIR/'results/l2').resolve()]
    if output_root.resolve() in protected:
        ap.error('v1 results must not overwrite historical results')
    reference_root = a.reference_results
    out_dir = output_root / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = Runner(a.target, alignment_device=a.alignment_device)
    loaded = {}
    for method in methods:
        path = out_dir / f'{method}.jsonl'
        if path.exists():
            existing = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if any(r.get('inference_api') != 'plm.catalog-direct.v1' for r in existing):
                ap.error(f'{path}: cannot mix normalization protocols')
        baseline_errors = {}
        if reference_root:
            ref = reference_root / a.dataset / f'{method}.jsonl'
            if not ref.exists():
                ap.error(f'Missing baseline: {ref}')
            baseline_errors = {r['name']: r['error'] for r in
                               map(json.loads, ref.read_text().splitlines()) if 'error' in r}
        done = _done(path)
        todo = [c for c in cases if c.name not in done
                and not (method == 'nw' and len(c.files) > 2)]  # nw — только пары
        print(f'== {method}: {len(todo)} к расчёту ({len(done)} уже есть)', flush=True)
        with open(path, 'a') as fh:
            for n, c in enumerate(todo, 1):
                rec = {'name': c.name, 'n_members': len(c.files), 'normalization': a.normalization, 'inference_api': 'plm.catalog-direct.v1'}
                if 'skip' in c.meta:
                    rec['error'] = 'skip: ' + c.meta['skip']
                elif c.name in baseline_errors:
                    rec['error'] = 'baseline exclusion: ' + baseline_errors[c.name]
                    rec['baseline_excluded'] = True
                else:
                    t0 = time.time()
                    try:
                        if c.name not in loaded:
                            loaded[c.name] = c.load()
                        prots = loaded[c.name]
                        res = runner.align(method, prots)
                        rec.update(score(res['columns'], c.references))
                        rec['dim'] = res['dim']
                        rec['cosine_devices'] = res.get('cosine_devices', [])
                        rec['alignment_device_requested'] = a.alignment_device
                        rec['lengths'] = [len(p.get_sequence()) for p in prots]
                        if len(prots) == 2:  # для графиков сопоставления
                            rec['pairs'] = sorted([dict(col)[0], dict(col)[1]] for col in res['columns']
                                                  if len(dict(col)) == 2)
                    except Exception as e:  # кейс не должен ронять весь прогон
                        rec['error'] = repr(e)
                    rec['seconds'] = round(time.time() - t0, 2)
                fh.write(json.dumps(rec) + '\n')
                fh.flush()
                if n % 10 == 0 or n == len(todo):
                    print(f'  {method}: {n}/{len(todo)}', flush=True)

    rows = summarize(out_dir)
    print(f'\n{"method":22} {"cases":>5} {"fail":>4} {"recall%":>8} {"pooled%":>8} {"prec%":>7} {"dim":>6}')
    for r in rows:
        print(f'{r["method"]:22} {r["cases"]:5} {r["failed"]:4} {r["mean_recall"]:8} '
              f'{r["pooled_recall"]:8} {r["mean_precision"]:7} {r["dim"]:>6}')
    if a.dataset == 'ripc':
        print_ripc_classes(out_dir)
    return 0


def print_ripc_classes(out_dir: Path):
    """Средний recall по классам RIPC (пара может входить в несколько классов)."""
    from .datasets import RIPC_CLASSES
    print(f'\nRIPC по классам, средний recall % (число пар):')
    print(f'{"method":22}' + ''.join(f'{k:>12}' for k in 'RIPC'))
    for f in sorted(out_dir.glob('*.jsonl')):
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        cells = []
        for k in 'RIPC':
            v = [r['recall'] for r in recs if k in RIPC_CLASSES.get(r['name'], '') and 'recall' in r]
            cells.append(f'{100 * sum(v) / len(v):7.1f} ({len(v):2})' if v else f'{"—":>12}')
        print(f'{f.stem:22}' + ''.join(f'{c:>12}' for c in cells))


if __name__ == '__main__':
    sys.exit(main())
