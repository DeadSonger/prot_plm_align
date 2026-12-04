"""Наборы эталонных структурных выравниваний доменов.

Каждый кейс приводится к общему виду `Case`: список PDB-файлов (по одной цепи на участника)
и эталон — список альтернатив, каждая альтернатива — список столбцов, столбец —
пары (номер участника, индекс остатка в PdbData.get_sequence()).

Наборы:
  oxbench        — OXBench 1.3 (Raghava et al. 2003): домены (3Dee/STAMP), 672 семейства (mref.id).
                   PDB-файлы скачиваются с RCSB, домены вырезаются по границам из файла выравнивания.
  ripc           — RIPC (Mayr et al. 2007): 23 пары доменов SCOP с повторами, большими инделами,
                   круговыми перестановками и конформационной вариабельностью.
  sisy-pairwise  — SISYPHUS (Andreeva et al. 2007), 130 пар с нетривиальными отношениями.
  sisy-multiple  — SISYPHUS, 105 множественных выравниваний.
RIPC и SISY берутся из архива STRA_EVAL (Berbalk et al. 2009):
  https://pbwww.services.came.sbg.ac.at/RSA/download/stra_eval.zip
"""
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

from Bio.Align import PairwiseAligner
from Bio.PDB import PDBIO, PDBParser, Select
from Bio.SeqUtils import seq1

from protein_repr.pdb_reader import PdbData, res_id_filter

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / 'data'
STRA_EVAL_DIR = DATA_DIR / 'benchmarks' / 'stra_eval' / 'STRA_EVAL'
OXBENCH_DIR = Path.home() / 'plm' / 'oxbench_1_3' / 'data'

Column = List[Tuple[int, int]]


@dataclass
class Case:
    dataset: str
    name: str
    files: List[str]
    chains: List[Optional[str]]
    references: List[List[Column]]          # альтернативы эталона
    meta: Dict = field(default_factory=dict)

    def load(self) -> List[PdbData]:
        return [PdbData(f, c) for f, c in zip(self.files, self.chains)]

    @property
    def n_ref_pairs(self) -> int:
        return max(sum(len(c) * (len(c) - 1) // 2 for c in alt) for alt in self.references)


class SkipCase(Exception):
    pass


def _chain_residues(chain):
    return [r for r in chain.get_residues() if r.id[0] in res_id_filter]


def _first_model_chain(path: str, chain_id: Optional[str]):
    struct = PDBParser(QUIET=True).get_structure(Path(path).stem, path)
    model = next(iter(struct))
    if chain_id is None:
        return next(iter(model))
    if chain_id not in model:
        raise SkipCase(f'{Path(path).name}: нет цепи {chain_id!r}')
    return model[chain_id]


# ---------------------------------------------------------------- STRA_EVAL (RIPC, SISY)

# Классы пар RIPC (https://pbwww.services.came.sbg.ac.at/?page_id=148):
# R — повторы, I — большие инделы, P — круговые перестановки, C — конформационная вариабельность.
RIPC_CLASSES = {
    'd1hcyb2-d1lnlb1': 'I', 'd1ay9b_-d1b12a_': 'I', 'd1gbga_-d1ovwa_': 'I', 'd1crla_-d1edea_': 'I',
    'd1jj7a_-d1lvga_': 'IC', 'd2adma1-d2hmyb_': 'I', 'd1an9a1-d1npxa1': 'I', 'd1nkla_-d1qdma1': 'P',
    'd1nlsa_-d2bqpa_': 'P', 'd1qasa2-d1rsya_': 'P', 'd1b5ta_-d1k87a2': 'RP', 'd1jwyb_-d1puja_': 'IP',
    'd1jwyb_-d1u0la2': 'IP', 'd1nw5a_-d2adma1': 'IP', 'd1gsaa1-d2hgsa1': 'PC', 'd1qq5a_-d3chya_': 'IP',
    'd1kiaa_-d1nw5a_': 'IP', 'd2bbma_-d4clna_': 'C', 'd1dlia1-d1mv8a1': 'C', 'd1hava_-d1kxfa_': 'IC',
    'd1l5ba_-d1l5ea_': 'C', 'd1ggga_-d1wdna_': 'C', 'd1d5fa_-d1nd7a_': 'IC',
}

_MEQ = re.compile(r'\s*(-?\d+)([A-Za-z]?)\s*:(\w*):(.?)')


def _parse_meq(text: str):
    m = _MEQ.match(text)
    if not m:
        raise SkipCase(f'не разобран остаток {text!r}')
    return int(m.group(1)), (m.group(2) or ' '), m.group(3), m.group(4)


def load_stra_eval(subset: str, root: Path = STRA_EVAL_DIR) -> Iterator[Case]:
    """subset: RIPC | SISY-pairwise | SISY-multiple"""
    base = Path(root) / subset
    if not base.exists():
        raise FileNotFoundError(f'{base}: скачайте и распакуйте stra_eval.zip')
    for xml in sorted((base / 'REFAL').glob('*.xml')):
        try:
            yield _stra_case(subset, base, xml)
        except SkipCase as e:
            yield Case(subset.lower(), xml.stem, [], [], [], {'skip': str(e)})


def _stra_case(subset: str, base: Path, xml: Path) -> Case:
    root = ET.parse(xml).getroot()
    members = [m.text.strip() for m in root.iter('member')]
    if len(set(members)) != len(members):
        raise SkipCase('один и тот же белок несколько раз (внутренние повторы)')

    alts_raw = []
    for alt in root.iter('alternative'):
        rows = [[_parse_meq(q.text) for q in row.iter('meq')] for row in alt.iter('row')]
        alts_raw.append(rows)
    if not alts_raw:
        raise SkipCase('нет эталонного выравнивания')

    chains, files, index, merged = [], [], [], []
    for k, m in enumerate(members):
        used = {row[k][3] for rows in alts_raw for row in rows if len(row) > k and row[k][0] is not None}
        used = {None if c in ('', ' ', '_') else c for c in used}
        path = base / 'PDB' / f'{m}.pdb'
        if not path.exists():
            # иногда цепь лежит в общем файле (1tluA -> 1tluAB.pdb) или в PDB/ соседнего набора архива
            dirs = [base / 'PDB'] + sorted(d for d in base.parent.glob('*/PDB') if d != base / 'PDB')
            alts = [p for d in dirs for p in sorted(d.glob(f'{m[:4]}*.pdb'))
                    if set(m[4:]) <= set(p.stem[4:])]
            # последний вариант — актуальная запись с RCSB (нумерация могла измениться: см. missing_residues)
            path = alts[0] if alts else _pdb_path(m[:4], DATA_DIR / 'pdb')
        if len(used) > 1:
            # домен из нескольких цепей (обмен сегментами, олигомеры): склеиваем цепи в одну
            order = [c for c in m[4:] if c in used] + sorted(c for c in used if c not in m[4:])
            out = base.parent / 'merged' / f'{m}.pdb'
            idx = _merge_chains(str(path), order, out)
            files.append(str(out))
            chains.append('A')
            index.append(idx)
            merged.append(m)
            continue
        cid = used.pop() if used else None
        chain = _first_model_chain(str(path), cid)
        files.append(str(path))
        chains.append(chain.id if cid is not None else None)
        index.append({(cid, r.id[1], r.id[2]): i for i, r in enumerate(_chain_residues(chain))})

    references, missing, total = [], 0, 0
    for rows in alts_raw:
        cols = []
        for row in rows:
            col = []
            for k, (num, icode, aa, cid) in enumerate(row):
                cid = None if cid in ('', ' ', '_') else cid
                i = index[k].get((cid, num, icode))
                total += 1
                if i is None:
                    missing += 1
                    continue
                col.append((k, i))
            if len(col) > 1:
                cols.append(col)
        references.append(cols)
    if missing > 0.2 * total:
        raise SkipCase(f'{missing}/{total} остатков эталона не найдены в PDB')
    meta = {'members': members}
    if missing:
        meta['missing_residues'] = missing
    if merged:
        meta['merged_chains'] = merged
    return Case(subset.lower(), xml.stem, files, chains, references, meta)


def _merge_chains(path: str, chain_ids: List[str], out: Path) -> Dict[Tuple, int]:
    """Цепи chain_ids склеиваются (в этом порядке) в одну цепь 'A' с номерами 1..N.
    Возвращает (исходная цепь, номер, icode) -> индекс остатка в склеенной цепи."""
    from Bio.PDB.Chain import Chain
    from Bio.PDB.Model import Model
    from Bio.PDB.Structure import Structure

    model = next(iter(PDBParser(QUIET=True).get_structure(out.stem, path)))
    new_chain, index, n = Chain('A'), {}, 0
    for cid in chain_ids:
        if cid not in model:
            raise SkipCase(f'{Path(path).name}: нет цепи {cid!r}')
        for r in _chain_residues(model[cid]):
            index[(cid, r.id[1], r.id[2])] = n
            n += 1
            r = r.copy()
            r.detach_parent()
            r.id = (r.id[0], n, ' ')
            new_chain.add(r)
    if not out.exists():
        s, m = Structure(out.stem), Model(0)
        s.add(m)
        m.add(new_chain)
        out.parent.mkdir(parents=True, exist_ok=True)
        io_ = PDBIO()
        io_.set_structure(s)
        io_.save(str(out))
    return index


# ---------------------------------------------------------------- OXBench

_DOM_HEAD = re.compile(r'^(\S+)\s+(\S+)\s+\{(.*)$')
_SEGMENT = re.compile(r'(\S)\s+(-?\d+)\s+(\S)\s+to\s+(\S)\s+(-?\d+)\s+(\S)')


def _pdb_path(pdb_id: str, pdb_dir: Path) -> Path:
    pdb_id = pdb_id.lower()
    path = pdb_dir / f'{pdb_id}.pdb'
    if not path.exists():
        pdb_dir.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(f'https://files.rcsb.org/download/{pdb_id}.pdb', path)
        except Exception as e:
            path.unlink(missing_ok=True)
            raise SkipCase(f'{pdb_id}: не скачан с RCSB ({e})')
    return path


def _parse_oxbench(path: Path):
    lines = path.read_text(errors='replace').splitlines()
    domains, names, block, i = {}, [], [], 0
    while i < len(lines):
        line = lines[i]
        m = _DOM_HEAD.match(line)
        if m and not line.startswith('>'):
            text = m.group(3)
            while '}' not in text and i + 1 < len(lines):
                i += 1
                text += ' ' + lines[i]
            head = text.split('}')[0]
            # сегменты идут до матрицы трансформации (числа с точкой)
            head = re.split(r'\s-?\d+\.\d+', head)[0]
            pdb = Path(m.group(1)).name
            pdb = re.sub(r'^pdb|\.ent$', '', pdb)[:4]
            domains[m.group(2)] = (pdb, _SEGMENT.findall(head))
        elif line.startswith('>'):
            names.append(line[1:].split()[0] if line[1:].split() else '')
        elif line.startswith('*'):
            i += 1
            while i < len(lines) and not lines[i].startswith('*'):
                block.append(lines[i])
                i += 1
        i += 1
    seq_cols = [(k, n) for k, n in enumerate(names) if n in domains]
    seqs = {n: ''.join(row[k] if k < len(row) else ' ' for row in block) for k, n in seq_cols}
    return domains, seqs


def _extract_domain(pdb_file: Path, segments, out: Path) -> str:
    chain_ids = {s[0] for s in segments} | {s[3] for s in segments}
    if len(chain_ids) != 1:
        raise SkipCase(f'{out.stem}: домен из нескольких цепей {sorted(chain_ids)}')
    cid = chain_ids.pop()
    cid = ' ' if cid == '_' else cid
    struct = PDBParser(QUIET=True).get_structure(out.stem, str(pdb_file))
    model = next(iter(struct))
    if cid not in model:
        # в старых PDB цепь без имени ('_'), в современных файлах RCSB она получила букву —
        # берём первую цепь, где есть граничные остатки домена
        bounds = [(int(s[1]), ' ' if s[2] == '_' else s[2]) for s in segments] + \
                 [(int(s[4]), ' ' if s[5] == '_' else s[5]) for s in segments]
        cands = [ch.id for ch in model
                 if all(b in {(r.id[1], r.id[2]) for r in _chain_residues(ch)} for b in bounds)]
        if not cands:
            raise SkipCase(f'{out.stem}: нет цепи {cid!r} (и подходящей цепи с границами домена)')
        cid = cands[0]
    residues = _chain_residues(model[cid])
    pos = {(r.id[1], r.id[2]): k for k, r in enumerate(residues)}
    keep = set()
    for c1, n1, i1, c2, n2, i2 in segments:
        a = pos.get((int(n1), ' ' if i1 == '_' else i1))
        b = pos.get((int(n2), ' ' if i2 == '_' else i2))
        if a is None or b is None:
            raise SkipCase(f'{out.stem}: граница сегмента {n1}{i1}-{n2}{i2} не найдена в PDB')
        keep.update(residues[k].full_id for k in range(a, b + 1))

    class _Sel(Select):
        def accept_model(self, m):
            return m.id == model.id

        def accept_chain(self, ch):
            return ch.id == cid

        def accept_residue(self, r):
            return r.full_id in keep

    out.parent.mkdir(parents=True, exist_ok=True)
    io_ = PDBIO()
    io_.set_structure(struct)
    io_.save(str(out), _Sel())
    return cid


def _map_sequence(ref_seq: str, pdb_seq: str) -> Dict[int, int]:
    """Индекс остатка в эталоне -> индекс в PDB-последовательности (с выравниванием при расхождениях)."""
    if ref_seq == pdb_seq:
        return {i: i for i in range(len(ref_seq))}
    al = PairwiseAligner(mode='global', match_score=2, mismatch_score=-1,
                         open_gap_score=-3, extend_gap_score=-0.5)
    a = al.align(ref_seq, pdb_seq)[0]
    mapping, same = {}, 0
    for (s1, e1), (s2, e2) in zip(*a.aligned):
        for d in range(e1 - s1):
            mapping[s1 + d] = s2 + d
            same += ref_seq[s1 + d] == pdb_seq[s2 + d]
    if same < 0.9 * len(ref_seq):
        raise SkipCase(f'последовательность в эталоне и PDB расходится ({same}/{len(ref_seq)})')
    return mapping


def load_oxbench(ids_file: str = 'mref.id', root: Path = OXBENCH_DIR,
                 pdb_dir: Path = DATA_DIR / 'pdb', out_dir: Path = DATA_DIR / 'benchmarks' / 'oxbench') -> Iterator[Case]:
    root = Path(root)
    families = (root / ids_file).read_text().split()
    for fam in families:
        try:
            yield _oxbench_case(fam, root / 'align' / fam, pdb_dir, out_dir)
        except SkipCase as e:
            yield Case('oxbench', fam, [], [], [], {'skip': str(e)})


def _oxbench_case(fam: str, path: Path, pdb_dir: Path, out_dir: Path) -> Case:
    domains, seqs = _parse_oxbench(path)
    if len(seqs) < 2:
        raise SkipCase('меньше двух последовательностей')
    names = list(seqs)
    files, chains, maps = [], [], []
    for n in names:
        pdb_id, segments = domains[n]
        if not segments:
            raise SkipCase(f'{n}: нет границ домена')
        out = out_dir / 'domains' / f'{n}.pdb'
        if not out.exists():
            _extract_domain(_pdb_path(pdb_id, pdb_dir), segments, out)
        prot = PdbData(str(out))
        ref = ''.join(c for c in seqs[n] if c.isalpha()).upper()
        maps.append(_map_sequence(ref, prot.get_sequence()))
        files.append(str(out))
        chains.append(None)

    # столбцы эталона: позиции, где у участника буква
    counters = [0] * len(names)
    width = max(len(s) for s in seqs.values())
    columns = []
    for col in range(width):
        c = []
        for k, n in enumerate(names):
            s = seqs[n]
            if col < len(s) and s[col].isalpha():
                j = maps[k].get(counters[k])
                if j is not None:
                    c.append((k, j))
                counters[k] += 1
        if len(c) > 1:
            columns.append(c)
    return Case('oxbench', fam, files, chains, [columns], {'members': names})


DATASETS = {
    'ripc': lambda: load_stra_eval('RIPC'),
    'sisy-pairwise': lambda: load_stra_eval('SISY-pairwise'),
    'sisy-multiple': lambda: load_stra_eval('SISY-multiple'),
    'oxbench': lambda: load_oxbench('mref.id'),
    'oxbench-pair': lambda: load_oxbench('mref_pair.id'),
    'oxbench-multi': lambda: load_oxbench('mref_multi.id'),
}
