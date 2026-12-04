"""Independent adapter process with registration and lease renewal."""
import argparse
import importlib
import os
import resource
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
import grpc
from . import transport as net
from .contracts import matrix_message, validate_protein
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc

class Adapter(rpc.AdapterServicer):
    def __init__(self, backend, token=None):
        self.backend, self.token = backend, token
        self.lock = threading.Lock()

    def Describe(self, request, context):
        net.authorize(context, self.token)
        return self.backend.descriptor

    def Health(self, request, context):
        net.authorize(context, self.token)
        return pb.Status(status='ok')

    def Encode(self, request, context):
        net.authorize(context, self.token)
        for p in request.proteins:
            try:
                validate_protein(p)
                d = self.backend.descriptor
                if 'pdb' in d.required_inputs and not p.pdb:
                    raise ValueError('PDB structure required')
                if d.max_length and len(p.sequence) > d.max_length:
                    raise ValueError('Maximum sequence length exceeded')
                while not self.lock.acquire(timeout=0.1):
                    net.remaining(context)
                try:
                    net.remaining(context)
                    start = time.perf_counter()
                    a, residues, metrics = self.backend.encode(p)
                    metrics.update(seconds=time.perf_counter()-start,
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, adapter=d.id)
                    net.remaining(context)
                    result = matrix_message(p, a, profiles=[pb.Profile(**metrics)])
                    del result.residues[:]
                    result.residues.extend(residues)
                finally:
                    self.lock.release()
                yield result
            except Exception as e:
                if not context.is_active(): return
                yield pb.Embedding(id=p.id, error=f'{type(e).__name__}: {e}')

def registration_loop(backend, endpoint, coordinator, stop, instance):
    registration_token = os.environ.get('PLM_REGISTRATION_TOKEN', os.environ.get('PLM_GRPC_TOKEN', ''))
    md = net.metadata(coordinator, registration_token)
    registered = False
    with net.channel(coordinator) as ch:
        stub = rpc.CoordinatorStub(ch)
        while not stop.is_set():
            try:
                if registered:
                    stub.Heartbeat(pb.Lease(id=backend.descriptor.id, instance=instance), metadata=md, timeout=10)
                else:
                    stub.Register(pb.Registration(descriptor=backend.descriptor, endpoint=endpoint,
                        instance=instance), metadata=md, timeout=10)
                    registered = True
                    print('ADAPTER_REGISTERED ' + backend.descriptor.id, flush=True)
            except grpc.RpcError as e:
                registered = False
                print('REGISTRATION_RETRY ' + e.code().name, flush=True)
            stop.wait(10)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--listen', action='append', required=True)
    ap.add_argument('--advertise', required=True)
    ap.add_argument('--coordinator', required=True)
    ap.add_argument('--factory', default='inference_service.model_backend:create')
    ap.add_argument('--model', required=True)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    net.metadata(args.coordinator, os.environ.get('PLM_REGISTRATION_TOKEN', os.environ.get('PLM_GRPC_TOKEN')))
    token = os.environ.get('PLM_ADAPTER_TOKEN')
    net.metadata(args.advertise, token)
    module, factory = args.factory.split(':', 1)
    backend = getattr(importlib.import_module(module), factory)(args.model, args.device)
    server = grpc.server(ThreadPoolExecutor(max_workers=8), options=net.OPTIONS)
    rpc.add_AdapterServicer_to_server(Adapter(backend, token), server)
    listeners = net.Listeners(server, args.listen, token)
    server.start()
    stop = threading.Event()
    worker = threading.Thread(target=registration_loop,
        args=(backend, args.advertise, args.coordinator, stop, uuid.uuid4().hex), daemon=True)
    worker.start()
    print('ADAPTER_READY ' + backend.descriptor.id, flush=True)
    try:
        net.wait_for_shutdown(server, listeners, stop)
    finally:
        stop.set()
        worker.join(timeout=11)

if __name__ == '__main__': main()
