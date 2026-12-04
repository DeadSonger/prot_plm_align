"""Built-in model adapters. This module is imported only by adapter processes."""
import hashlib
import importlib.metadata
import tempfile
from pathlib import Path
import numpy as np
from .contracts import residue_key
from .v1 import inference_pb2 as pb

def state_digest(module):
    """Fingerprint actual loaded parameters, not a mutable checkpoint label."""
    import torch
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(str((tuple(value.shape), value.dtype)).encode())
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        h.update(memoryview(raw))
    return h.hexdigest()

class Backend:
    def __init__(self, name, device):
        import torch
        self.device = torch.device(device)
        self.name = name
        if name.startswith('esm2_'):
            from models_api.esm_2_model import Esm2Model
            self.model = Esm2Model(name, device=device)
            module = self.model._model
            dim, layers = module.embed_dim, [self.model._repr_layer]
            required = ['sequence']
        elif name == 'prot_t5':
            from models_api.prot_t5_model import ProtT5Model
            self.model = ProtT5Model(device=device)
            module = self.model._model
            dim, layers, required = module.config.d_model * 16, list(range(-16, 0)), ['sequence']
        elif name == 'prost_t5':
            from models_api.prost_t5_model import ProstT5Model
            self.model = ProstT5Model(device=device)
            module = self.model._model
            dim, layers, required = module.config.d_model, [-1], ['sequence', 'pdb']
        elif name == 'saprot_650m_af2':
            from models_api.saprot_model import SaProtModel
            self.model = SaProtModel(device=device)
            module = self.model._model
            dim, layers, required = 1280, [-1], ['sequence', 'pdb']
        elif name.startswith('esm_gearnet_'):
            from models_api.esm_gearnet_model import EsmGearnetModel, EsmGearnetModelType
            kind = {'dist':'DIST', 'angle':'ANGLE', 'dihedral':'DIHEDRAL', 'attr':'ATTR', 'mc':'MC', 'siamdiff':'SIAMDIFF'}[name[12:]]
            self.model = EsmGearnetModel(EsmGearnetModelType[kind], device=device)
            module = self.model._esm_gearnet
            dim, layers, required = 4352, [-1], ['sequence', 'pdb']
        else:
            raise ValueError('Unknown built-in model: ' + name)
        source = Path(__file__).resolve()
        h = hashlib.sha256(source.read_bytes())
        import inspect
        h.update(Path(inspect.getfile(type(self.model))).read_bytes())
        from protein_repr.pdb_reader import PdbData
        h.update(Path(inspect.getfile(PdbData)).read_bytes())
        for package in ('torch', 'transformers', 'mini3di', 'biopython', 'torchdrug', 'fair-esm'):
            try: h.update((package + importlib.metadata.version(package)).encode())
            except importlib.metadata.PackageNotFoundError: pass
        d = pb.Descriptor(name=name, implementation=h.hexdigest(), weights=state_digest(module),
            layers=layers, dimension=dim, required_inputs=required, max_batch=1,
            preprocessing='original-model-preprocessing-v1;fp32;strict-residue-mapping')
        d.id = name + '@' + hashlib.sha256(d.SerializeToString(deterministic=True)).hexdigest()[:20]
        self.descriptor = d

    def encode(self, protein):
        # gRPC runs in worker threads; CUDA's current device is thread-local.
        from contextlib import nullcontext
        import torch
        with torch.cuda.device(self.device) if self.device.type == 'cuda' else nullcontext():
            return self._encode(protein)

    def _encode(self, protein):
        import torch
        from protein_repr.pdb_reader import PdbData
        with tempfile.TemporaryDirectory(prefix='plm-adapter-') as directory:
            if 'pdb' in self.descriptor.required_inputs:
                path = Path(directory)/'input.pdb'
                path.write_bytes(protein.pdb)
                p = PdbData(str(path))
                chains = list(p.get_structure().get_chains())
                if len(chains) != 1:
                    raise ValueError('Adapter requires exactly one PDB chain')
                from protein_repr.pdb_reader import res_id_filter
                observed = [(chains[0].id, r.id[1], r.id[2].strip()) for r in chains[0].get_residues() if r.id[0] in res_id_filter]
                expected = [residue_key(r) for r in protein.residues]
                if observed != expected or p.get_sequence() != protein.sequence:
                    raise ValueError('PDB sequence/residue identifiers differ from request')
            else:
                class Sequence:
                    def get_id(self): return protein.id
                    def get_sequence(self): return protein.sequence
                p = Sequence()
            cuda = self.device.type == 'cuda'
            if cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            _, values = self.model.transform([p])
            metrics = {}
            if cuda:
                torch.cuda.synchronize(self.device)
                metrics = dict(gpu_peak_allocated=torch.cuda.max_memory_allocated(self.device),
                               gpu_peak_reserved=torch.cuda.max_memory_reserved(self.device))
            a = values[0]
            a = a.detach().float().cpu().numpy() if torch.is_tensor(a) else np.asarray(a, dtype=np.float32)
            if a.shape != (len(protein.residues), self.descriptor.dimension) or not np.isfinite(a).all():
                raise ValueError('Model output violates residue/dimension contract')
            return a, protein.residues, metrics

def create(model, device):
    return Backend(model, device)
