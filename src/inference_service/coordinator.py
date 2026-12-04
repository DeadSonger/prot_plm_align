"""Adapter catalog and registration leases. No inference or matrix processing."""
import argparse
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import grpc
from . import transport as net
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc


class Coordinator(rpc.CoordinatorServicer):
    def __init__(self, token=None, registration_token=None, lease_seconds=30):
        self.token = token
        self.registration_token = registration_token or token
        self.lease_seconds = lease_seconds
        self.entries = {}
        self.lock = threading.RLock()

    def Health(self, request, context):
        net.authorize(context, self.token)
        return pb.Status(status='ok')

    def ListAdapters(self, request, context):
        net.authorize(context, self.token)
        with self.lock:
            return pb.Catalog(adapters=[pb.CatalogEntry(
                descriptor=e['registration'].descriptor,
                endpoint=e['registration'].endpoint,
                instance=e['registration'].instance,
                available=time.monotonic()-e['seen'] < self.lease_seconds)
                for _,e in sorted(self.entries.items())])

    def Register(self, request, context):
        net.authorize(context, self.registration_token)
        d = request.descriptor
        if not all((d.id, d.name, d.implementation, d.weights, d.dimension,
                    request.instance, request.endpoint)):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, 'Incomplete adapter descriptor')
        if not d.required_inputs or set(d.required_inputs)-{'sequence','pdb'}:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, 'Unsupported input requirements')
        try:
            net.socket_path(request.endpoint)
        except ValueError:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, 'Invalid advertised endpoint')
        # Registry trusts authenticated registration. Clients verify Describe on
        # the advertised endpoint before using the configuration or its cache.
        with self.lock:
            old = self.entries.get(d.id)
            if old and old['registration'].instance != request.instance and time.monotonic()-old['seen'] < self.lease_seconds:
                context.abort(grpc.StatusCode.ALREADY_EXISTS, 'Active adapter id already registered')
            copy = pb.Registration()
            copy.CopyFrom(request)
            copy.DiscardUnknownFields()
            self.entries[d.id] = dict(registration=copy, seen=time.monotonic())
        return pb.Status(status='registered')

    def Heartbeat(self, request, context):
        net.authorize(context, self.registration_token)
        with self.lock:
            e = self.entries.get(request.id)
            if not e or e['registration'].instance != request.instance:
                context.abort(grpc.StatusCode.NOT_FOUND, 'Registration required')
            e['seen'] = time.monotonic()
        return pb.Status(status='ok')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--listen', action='append', required=True)
    ap.add_argument('--lease-seconds', type=float, default=30)
    args = ap.parse_args()
    if args.lease_seconds <= 0: ap.error('Lease must be positive')
    token = os.environ.get('PLM_GRPC_TOKEN')
    server = grpc.server(ThreadPoolExecutor(max_workers=16), options=net.OPTIONS)
    rpc.add_CoordinatorServicer_to_server(Coordinator(token,
        os.environ.get('PLM_REGISTRATION_TOKEN', token), args.lease_seconds), server)
    listeners = net.Listeners(server, args.listen, token)
    server.start()
    print('CATALOG_READY', flush=True)
    net.wait_for_shutdown(server, listeners)


if __name__ == '__main__': main()
