
from typing import List, Tuple
import numpy as np
from protein_repr.pdb_reader import PdbData
from .model_interface import ProteinEncoder

from torchdrug import models, data, transforms, layers
from torchdrug.layers import geometry
from esm_gearnet.gearnet import model

import torch

class EsmGearnetModel(ProteinEncoder):
    def __init__(self, checkpoint_path):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        torch_load = torch.load
        def new_load(*args, **kw_args) :
            if 'weights_only' not in kw_args:
                kw_args['weights_only'] = False
            return torch_load(*args, **kw_args)
        torch.load = new_load

        self._esm_gearnet = model.FusionNetwork(
            sequence_model = models.ESM(
                path = 'external/esm-model-weights',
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
            protein = data.Protein.from_pdb(prot.get_filename())
            protein = protein.subgraph(protein.atom_type != 0)
            if hasattr(protein, "residue_feature") and protein.residue_feature is not None:
                protein.residue_feature = protein.residue_feature.to_dense()
            item = {"graph": protein}
            item = transforms.Compose([
                transforms.ProteinView('residue')
            ])(item)
            graph = self._graph_constructor(data.Protein.pack([item['graph']]))
            
            embedings = self._esm_gearnet(graph, graph.node_feature.float())
            
            seqs_id.append(prot.get_id())
            seqs_val.append(embedings['node_feature'].cpu().data)

        return seqs_id, seqs_val
