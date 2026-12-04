import io

def pdb_bytes(prot) -> bytes:
    """Цепь PdbData в виде PDB-файла: ровно те остатки, что возвращают get_sequence()/get_res_ids()."""
    from Bio.PDB import PDBIO, Select
    from protein_repr.pdb_reader import res_id_filter

    keep = set()
    residues = [r for r in prot._chain.get_residues() if r.id[0] in res_id_filter]
    end = None if prot._end_index is None else prot._end_index + 1
    for r in residues[prot._start_index:end]:
        keep.add(r.full_id)

    normalize_residues = set()
    for residue in prot._chain.get_residues():
        codes = {a.get_altloc() for a in residue.get_unpacked_list() if a.get_altloc() != ' '}
        if codes and 'A' not in codes:
            normalize_residues.add(residue.full_id)

    class _Sel(Select):
        def accept_chain(self, chain):
            return chain.id == prot._chain.id and chain.get_parent().id == prot._chain.get_parent().id

        def accept_residue(self, residue):
            return residue.full_id in keep

        def accept_atom(self, atom):
            residue = atom.get_parent()
            if residue.full_id in normalize_residues and atom.is_disordered():
                return atom.get_altloc() == residue[atom.id].get_altloc()
            return True

    io_ = PDBIO()
    io_.set_structure(prot.get_structure())
    buf = io.StringIO()
    io_.save(buf, _Sel())
    lines = buf.getvalue().splitlines(keepends=True)
    altlocs = {}
    for line in lines:
        if line.startswith(('ATOM  ', 'HETATM')) and line[16] != ' ':
            altlocs.setdefault(line[21:27], set()).add(line[16])
    # RDKit ignores non-A conformers. For residues with no A conformer,
    # accept_atom kept Bio.PDB's selected (highest occupancy) atoms.
    # Clear their flags without changing coordinates or residue numbering.
    normalize = {key for key, values in altlocs.items() if 'A' not in values}
    lines = [line[:16] + ' ' + line[17:]
             if line.startswith(('ATOM  ', 'HETATM'))
             and line[21:27] in normalize else line for line in lines]
    return ''.join(lines).encode()
