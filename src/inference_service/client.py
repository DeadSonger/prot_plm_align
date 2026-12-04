"""Discover adapters via catalog; obtain and compose matrices directly."""
import hashlib
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import grpc
import numpy as np
from . import transport as net
from .contracts import align_matrix, matrix_message, normalize, validate_protein
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc


def default_endpoint():
    return 'unix://' + str(Path(os.environ.get('XDG_RUNTIME_DIR', '/tmp')) / f'plm-{os.getuid()}' / 'coordinator.sock')


class RequestStopped(grpc.RpcError):
    def __init__(self, code): self._code = code
    def code(self): return self._code
    def details(self): return self._code.name
    def __str__(self): return self.details()


@contextmanager
def cancellable(call, cancel):
    done = threading.Event()
    def watch():
        while not done.wait(.02):
            if cancel.is_set():
                call.cancel()
                return
    worker = threading.Thread(target=watch, daemon=True) if cancel is not None else None
    if worker: worker.start()
    try:
        yield call
    except grpc.FutureCancelledError:
        raise RequestStopped(grpc.StatusCode.CANCELLED) from None
    finally:
        done.set()
        call.cancel()
        if worker: worker.join()


class EmbeddingClient:
    def __init__(self, target=None, token=None, timeout=3600, *, adapter_token=None,
                 adapter_tokens=None, endpoint_overrides=None, cache=None, parallel=True):
        self.target = target or os.environ.get('PLM_GRPC_TARGET') or default_endpoint()
        self.timeout = timeout
        self.parallel = parallel
        self._md = net.metadata(self.target, token or os.environ.get('PLM_GRPC_TOKEN'))
        self._channel = net.channel(self.target)
        self.stub = rpc.CoordinatorStub(self._channel)
        self.adapter_token = adapter_token or os.environ.get('PLM_ADAPTER_TOKEN')
        self.adapter_tokens = dict(adapter_tokens or {})
        self.endpoint_overrides = dict(endpoint_overrides or {})
        # Opt-in and separate from historical coordinator caches.
        cache = cache if cache is not None else os.environ.get('PLM_CLIENT_CACHE')
        self.cache = Path(cache) if cache else None
        self._channels = {}
        self._channel_lock = threading.Lock()

    def close(self):
        self._channel.close()
        with self._channel_lock:
            for ch in self._channels.values(): ch.close()
            self._channels.clear()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    def health(self):
        return self.stub.Health(pb.Empty(), metadata=self._md, timeout=min(30,self.timeout)).status

    def list_adapters(self):
        return self.stub.ListAdapters(pb.Empty(), metadata=self._md, timeout=min(30,self.timeout))

    @staticmethod
    def _select(names, catalog):
        if not names or len(set(names)) != len(names):
            raise ValueError('Nonempty unique ordered adapters required')
        entries = []
        for name in names:
            matches = [e for e in catalog.adapters if e.available and e.descriptor.id == name]
            if not matches:
                matches = [e for e in catalog.adapters if e.available and e.descriptor.name == name]
            if len(matches) != 1:
                raise ValueError(f'Adapter {name!r}: expected one available configuration; found {len(matches)}')
            entry = matches[0]
            if not entry.endpoint:
                raise ValueError('Catalog has no adapter endpoint; upgrade the catalog service')
            entries.append(entry)
        if len({e.descriptor.id for e in entries}) != len(entries):
            raise ValueError('Duplicate adapter configurations')
        return entries

    def resolve(self, names):
        return [e.descriptor.id for e in self._select(names, self.list_adapters())]

    def _adapter(self, entry):
        endpoint = self.endpoint_overrides.get(entry.endpoint, entry.endpoint)
        token = self.adapter_tokens.get(entry.descriptor.id,
                    self.adapter_tokens.get(entry.endpoint, self.adapter_token))
        md = net.metadata(endpoint, token)
        with self._channel_lock:
            if endpoint not in self._channels:
                self._channels[endpoint] = net.channel(endpoint)
            ch = self._channels[endpoint]
        return rpc.AdapterStub(ch), md

    def embed_iter(self, adapters, proteins, *, timeout=None, cancel=None):
        proteins, adapters = list(proteins), list(adapters)
        if not proteins: raise ValueError('Nonempty proteins required')
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        def remaining():
            if cancel is not None and cancel.is_set():
                raise RequestStopped(grpc.StatusCode.CANCELLED)
            left = deadline-time.monotonic()
            if left <= 0: raise RequestStopped(grpc.StatusCode.DEADLINE_EXCEEDED)
            return left
        call = self.stub.ListAdapters.future(pb.Empty(), metadata=self._md, timeout=remaining())
        with cancellable(call, cancel):
            catalog = call.result()
        entries = self._select(adapters, catalog)
        for p in proteins:
            validate_protein(p)
            for e in entries:
                d = e.descriptor
                if 'pdb' in d.required_inputs and not p.pdb:
                    raise ValueError(f'{d.id} requires PDB structure')
                if d.max_length and len(p.sequence)>d.max_length:
                    raise ValueError(f'{d.id} maximum length exceeded')
        connections = []
        for e in entries:
            stub, md = self._adapter(e)
            call = stub.Describe.future(pb.Empty(), metadata=md, timeout=remaining())
            with cancellable(call, cancel):
                actual = call.result()
            if actual != e.descriptor:
                raise ValueError('Adapter descriptor differs from catalog; refresh registration')
            connections.append((stub,md))
        def fetch(p, e, connection):
            stub, md = connection
            remaining()
            d = e.descriptor
            path = None
            if self.cache:
                key = hashlib.sha256(d.SerializeToString(deterministic=True)+p.SerializeToString(deterministic=True)).hexdigest()
                path = self.cache/(key+'.npy')
            a = None
            if path and path.exists():
                try:
                    cached = np.load(path,allow_pickle=False)
                    if cached.dtype == np.float32 and cached.shape == (len(p.residues),d.dimension) and np.isfinite(cached).all():
                        a = cached
                except (OSError,ValueError): pass
            if a is not None:
                profiles = [pb.Profile(adapter=d.id,cache_hit=True)]
            else:
                wire = p
                if 'pdb' not in d.required_inputs and p.pdb:
                    wire = pb.Protein()
                    wire.CopyFrom(p)
                    wire.ClearField('pdb')
                stream = stub.Encode(pb.EncodeRequest(proteins=[wire]), metadata=md, timeout=remaining())
                with cancellable(stream,cancel):
                    replies = list(stream)
                if len(replies) != 1: raise ValueError('Expected exactly one adapter response')
                a = align_matrix(replies[0],p,d.dimension)
                profiles = list(replies[0].profiles)
                if path:
                    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
                    fd,tmp = tempfile.mkstemp(dir=path.parent)
                    try:
                        with os.fdopen(fd,'wb') as f: np.save(f,a,allow_pickle=False)
                        os.replace(tmp,path)
                    finally:
                        if os.path.exists(tmp): os.unlink(tmp)
            return normalize(a), profiles

        # Bound in-flight work to one protein and at most eight adapters.
        # Preserve streaming order, cache keys, per-protein errors and deadlines.
        with ThreadPoolExecutor(max_workers=min(8,len(entries)) if self.parallel else 1) as pool:
            for p in proteins:
                arrays, blocks, profiles, offset = [], [], [], 0
                try:
                    futures = [pool.submit(fetch,p,e,c) for e,c in zip(entries,connections)]
                    for e,future in zip(entries,futures):
                        d = e.descriptor
                        a, ps = future.result()
                        arrays.append(a)
                        profiles.extend(ps)
                        blocks.append(pb.Block(descriptor=d,start=offset,end=offset+d.dimension))
                        offset += d.dimension
                    remaining()
                    yield matrix_message(p,np.concatenate(arrays,axis=1),blocks=blocks,profiles=profiles)
                except grpc.RpcError as e:
                    if e.code() in (grpc.StatusCode.CANCELLED,grpc.StatusCode.DEADLINE_EXCEEDED): raise
                    yield pb.Embedding(id=p.id,error='Adapter transport error: '+e.code().name)
                except (OSError,ValueError) as e:
                    yield pb.Embedding(id=p.id,error=str(e))
                finally:
                    # Do not let failed proteins accumulate queued adapter calls.
                    for future in futures:
                        if not future.cancel():
                            try: future.result()
                            except Exception: pass

    def embed(self, adapters, proteins, **kwargs):
        responses = list(self.embed_iter(adapters,proteins,**kwargs))
        for r in responses:
            if r.error: raise RuntimeError(f'{r.id}: {r.error}')
        return responses


    def representations(self, adapters, data):
        import torch
        from protein_repr.protein_representation import ProteinRepresentation
        from .contracts import read_matrix
        proteins = [protein_message(p) for p in data]
        responses = self.embed(adapters, proteins)
        self.last_responses = responses
        return [ProteinRepresentation(p.id, list(p.sequence),
                [(r.chain, r.number, r.insertion) for r in p.residues],
                torch.from_numpy(read_matrix(r).copy())) for p, r in zip(proteins, responses)]

def protein_message(prot):
    """Serialize selected residues once; no model-specific client preprocessing."""
    from .pdb_payload import pdb_bytes
    from protein_repr.pdb_reader import res_id_filter
    residues = [r for r in prot._chain.get_residues() if r.id[0] in res_id_filter]
    end = None if prot._end_index is None else prot._end_index + 1
    residues = residues[prot._start_index:end]
    return pb.Protein(id=prot.get_id(), sequence=prot.get_sequence(), pdb=pdb_bytes(prot),
        residues=[pb.ResidueId(chain=prot._chain.id, number=r.id[1], insertion=r.id[2].strip()) for r in residues])
