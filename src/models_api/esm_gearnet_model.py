
from typing import List, Tuple
from enum import Enum
import numpy as np
import os
import shutil
from tqdm.auto import tqdm
import requests
from pathlib import Path
from protein_repr.pdb_reader import PdbData
from .model_interface import ProteinEncoder

from torchdrug import models, data, transforms, layers
from torchdrug.layers import geometry
from third_party.esm_gearnet.gearnet import model

import torch
from rdkit import Chem

class EsmGearnetModelType(Enum):
    ANGLE = 'angle_esm_gearnet'
    ATTR = 'attr_esm_gearnet'
    DIHEDRAL = 'dihedral_esm_gearnet'
    DIST = 'dist_esm_gearnet'
    MC = 'mc_esm_gearnet'
    SIAMDIFF = 'siamdiff_esm_gearnet'

# see https://zenodo.org/records/10034578
# see https://github.com/DeepGraphLearning/ESM-GearNet?tab=readme-ov-file
WEIGHTS_LOAD_TABLE = {
    EsmGearnetModelType.ANGLE: 'https://zenodo.org/records/10034578/files/angle_esm_gearnet.pth',
    EsmGearnetModelType.ATTR: 'https://zenodo.org/records/10034578/files/attr_esm_gearnet.pth',
    EsmGearnetModelType.DIHEDRAL: 'https://zenodo.org/records/10034578/files/dihedral_esm_gearnet.pth',
    EsmGearnetModelType.DIST: 'https://zenodo.org/records/10034578/files/dist_esm_gearnet.pth',
    EsmGearnetModelType.MC: 'https://zenodo.org/records/10034578/files/mc_esm_gearnet.pth',
    EsmGearnetModelType.SIAMDIFF: 'https://zenodo.org/records/10034578/files/siamdiff_esm_gearnet.pth',
}


def download_file(url: str, filename: Path, chunk_size=8192):
    tmp_dir = "/tmp"
    tmp_path = os.path.join(tmp_dir, os.path.basename(filename) + ".download")

    with requests.get(url, stream=True) as r:
        r.raise_for_status()

        total = int(r.headers.get("content-length", 0))

        with open(tmp_path, "wb") as f, tqdm(
            total=total if total else None,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=str(filename.name),
        ) as bar:

            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    size = f.write(chunk)
                    bar.update(size)

    shutil.move(tmp_path, filename)


class EsmGearnetModel(ProteinEncoder):
    def __init__(self, type: EsmGearnetModelType, device=None):
        cache_path = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'esm_gearnet'
        if not cache_path.exists():
            cache_path.mkdir(parents=True)
        checkpoint_path = cache_path / f'{type}.pth'

        if not checkpoint_path.exists():
            url = WEIGHTS_LOAD_TABLE[type]
            download_file(url, checkpoint_path)

        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        torch_load = torch.load
        def new_load(*args, **kw_args) :
            if 'weights_only' not in kw_args:
                kw_args['weights_only'] = False
            return torch_load(*args, **kw_args)
        torch.load = new_load

        self._esm_gearnet = model.FusionNetwork(
            sequence_model = models.ESM(
                path = cache_path / 'esm-model-weights',
                model = 'ESM-2-650M',
            ),
            structure_model = models.GearNet(
                input_dim = 1280,
                hidden_dims = [512, 512, 512, 512, 512, 512],
                batch_norm = True,
                concat_hidden= True,
                short_cut = True,
                readout = 'sum',
                num_relation = 7
            )
        )
        loaded_state = torch.load(checkpoint_path, map_location='cpu')
        self._esm_gearnet.load_state_dict(loaded_state)
        self._esm_gearnet = self._esm_gearnet.eval().to(self._device)

        torch.load = torch_load

        self._graph_constructor = layers.GraphConstruction(
            node_layers=[geometry.AlphaCarbonNode()],
            edge_layers=[
                geometry.SequentialEdge(max_distance=2),
                geometry.SpatialEdge(radius=10.0),
                geometry.KNNEdge(k=10, min_distance=5)
            ],
            edge_feature=None
        )

    @staticmethod
    def get_id() -> str:
        return "esm_gearnet"

    def transform(self, pdbs: List[PdbData]) -> Tuple[List[str], List[np.ndarray]]:
        seqs_id = []
        seqs_val = []

        for prot in pdbs:
            try:
                protein = data.Protein.from_pdb(prot.get_filename())
            except ValueError as exc:
                if "RDKit cannot read PDB file" not in str(exc):
                    raise
                # Close contacts can create spurious covalent bonds in RDKit.
                # GearNet below rebuilds edges from CA geometry / sequence,
                # so inferred chemical bonds are not part of its input.
                mol = Chem.MolFromPDBFile(prot.get_filename(), proximityBonding=False)
                if mol is None:
                    raise
                protein = data.Protein.from_molecule(mol)
            protein = protein.subgraph(protein.atom_type != 0)
            if hasattr(protein, "residue_feature") and protein.residue_feature is not None:
                protein.residue_feature = protein.residue_feature.to_dense()
            item = {"graph": protein}
            item = transforms.Compose([
                transforms.ProteinView('residue')
            ])(item)
            with torch.no_grad():
                graph = self._graph_constructor(data.Protein.pack([item['graph']]).to(self._device))
                if int(graph.num_node) != int(protein.num_residue):
                    raise ValueError(
                        f"GearNet requires one CA node per residue: "
                        f"{int(graph.num_node)} nodes for {int(protein.num_residue)} residues")
                # TorchDrug applies the ESM-1b limit (1022) to ESM-2 too.
                # ESM-2 uses rotary positions; retain the full input, as in Esm2Model.
                # Truncation here would mismatch the sequence features and GearNet graph.
                seq_model = self._esm_gearnet.sequence_model
                seq_model.max_input_length = max(seq_model.max_input_length, int(graph.num_residue))
                embedings = self._esm_gearnet(graph, graph.node_feature.float())

            seqs_id.append(prot.get_id())
            seqs_val.append(embedings['node_feature'].cpu().data)

        return seqs_id, seqs_val
