from typing import List, NamedTuple
import models_api
from protein_repr.pdb_reader import PdbData
from sklearn.decomposition import PCA
import numpy as np

class ProteinRepresentation(NamedTuple):
    name: str 
    residues: List[str]
    residues_ids: List[int]
    vector: np.ndarray


class EncoderModelParams(NamedTuple):
    model: models_api.ProteinEncoder
    window_size: int | None
    pca: int | None

def make_pca(data: List[np.ndarray], n_components: int) -> np.ndarray:
    l = sum([i.shape[0] for i in data])
    w = data[0].shape[1]
    total = np.zeros((l, w), dtype=data[0].dtype)

    offset = 0
    for i, v in enumerate(data):
        l = data[i].shape[0]
        total[offset:offset+l, :] = data[i]
        offset += l
    
    pca = PCA(n_components=n_components)
    res = pca.fit_transform(total)

    result = []
    offset = 0
    for i, v in enumerate(data):
        l = data[i].shape[0]
        result.append(res[offset:offset+l, :])
        offset += l
    
    return result

class ProteinRepresentationFabric:
    def __init__(self, encores_info: List[EncoderModelParams]):
        self._encoders_info = encores_info

    def encode_with_params(self, data: List[PdbData], params: EncoderModelParams) -> np.ndarray:        
        model = params.model
        embedings = model.transform(data)[1]
        
        if params.pca is not None:
            embedings = make_pca(embedings, params.pca)
        if params.window_size is not None:
            for i, embeding in enumerate(embedings):
                count = np.ones(embeding.shape[0], dtype=np.float32)
                result = embeding.copy()
                for w in range(1, params.window_size // 2 + 1):
                    result[w:] += embeding[:-w]
                    count[w:] += 1
                    result[:-w] += embeding[w:]
                    count[:-w] += 1
                result /= count.reshape(-1, 1)
                embedings[i] = result

        return embedings

    def getProteinRepresentation(self, data: List[PdbData]) -> List[ProteinRepresentation]:
        embedings = []
        for params in self._encoders_info:
            embedings.append(
                self.encode_with_params(data, params)
            )

        result = []

        if len(embedings) == 1:
            for i, info in enumerate(embedings[0]):
                result.append(ProteinRepresentation(
                    data[i].get_id(),
                    data[i].get_res(),
                    data[i].get_res_ids(),
                    info)
                )
        else:
            for i, info in enumerate(zip(*embedings)):
                try:
                    v = np.concatenate(info, axis=1)
                    # v = v / ((v**2).sum(-1)**0.5)[..., np.newaxis]
                    result.append(ProteinRepresentation(
                        data[i].get_id(),
                        data[i].get_res(),
                        data[i].get_res_ids(),
                        v)
                    )
                except Exception as e:
                    print(f'failed to process {data[i].get_id()}: {e}')
        
        return result
           