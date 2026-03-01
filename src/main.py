import glob
import tqdm
import sys
import numpy as np

# from torch.multiprocessing import Pool, set_start_method

from models_api import Esm2Model, ProstT5Model, ProtT5Model
from protein_repr.protein_representation import ProteinRepresentationFabric, EncoderModelParams
from algo.multiple_alignment import multiple_alignment
from algo.pair_alignment import calc_dist_mat
from protein_repr.pdb_reader import PdbData
from utils.ox_bench import OxBenchAlignment

if __name__ == '__main__':
    esm2_model = Esm2Model()
    #prost_t5_model = ProstT5Model()
    fabric = ProteinRepresentationFabric([
        EncoderModelParams(esm2_model, None, None),
        #EncoderModelParams(prost_t5_model, None, None)
    ])

    with open('external/ox_bench_valid_piarwise.txt', 'r') as f:
        filenames = f.readlines()

    set_start_method('spawn', force=True)

    def process(fn):
        fn = fn[:-1]
        try:
            prot_info = OxBenchAlignment(f'data/data/pairwise/{fn}').get_pdb_datas()
            prot_info = dict( (p.filename[:7], p) for p in prot_info.values() )
            pdbs = [
                PdbData(
                    f'data/data/pdb/{pi.filename}',
                    pi.chain_id,
                    pi.start_index,
                    pi.start_index + len(pi.sequence.replace('.', '')) - 1
                ) for _, pi in prot_info.items()]

            reprs = fabric.getProteinRepresentation(pdbs)
            result = multiple_alignment(reprs)

            l1 = reprs[0].vector.shape[0]
            l2 = reprs[1].vector.shape[0]

            orig_map = np.zeros((l1, l2))
            for couple in zip(prot_info[reprs[0].name[:7]].indicies, prot_info[reprs[1].name[:7]].indicies):
                if couple[0] != -1 and couple[1] != -1:
                    orig_map[couple[0], couple[1]] = 1

            align_map = np.zeros((l1, l2))
            indecies = dict()
            for i, p in enumerate(result.protos):
                for j, r in enumerate(reprs):
                    if p.name == r.name:
                        indecies[i] = j
                        break

            for line in result.align:
                d = dict(line)
                if 0 in d and 1 in d:
                    align_map[d[indecies[0]], d[indecies[1]]] = 1

            file_id = fn.split('/')[-1]
            result = (align_map * orig_map).sum() / orig_map.sum()
            return (file_id, result)
        except Exception as e:
            print(e)
            return None

    with Pool(10) as p:
        results = list(tqdm.tqdm(p.imap(process, filenames)))

    with open('/root/plm_oxbench_result.txt', 'w') as f:
        for v in results:
            if v is None: continue
            idx, res = v
            f.write(f'{idx} -- {res}\n')

