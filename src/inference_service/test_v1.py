"""Real multi-process integration tests: python -m unittest inference_service.test_v1 -v."""
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import grpc
import numpy as np
from . import transport as net
from .client import EmbeddingClient
from .contracts import normalize, read_matrix
from .coordinator import Coordinator
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc

def protein(name='p'):
    return pb.Protein(id=name, sequence='ACD', residues=[pb.ResidueId(chain='A', number=i) for i in range(1,4)])

def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return f'127.0.0.1:{s.getsockname()[1]}'

class Integration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='plmtest-')
        self.root = Path(self.temp.name)
        self.processes = []
        self.env = dict(os.environ, PLM_GRPC_TOKEN='client-test', PLM_REGISTRATION_TOKEN='register-test', PLM_ADAPTER_TOKEN='adapter-test')

    def tearDown(self):
        for p, log in reversed(self.processes):
            if p.poll() is None: p.terminate()
            try: p.wait(timeout=5)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            log.close()
        self.temp.cleanup()

    def start(self, module, *args):
        log = open(self.root/f'{len(self.processes)}.log', 'w+')
        p = subprocess.Popen([sys.executable, '-m', module, *args], env=self.env, stdout=log, stderr=log)
        self.processes.append((p, log))
        return p

    def wait(self, condition, timeout=12):
        until = time.monotonic()+timeout
        while time.monotonic()<until:
            try:
                if condition(): return
            except (grpc.RpcError, ValueError): pass
            time.sleep(.1)
        logs = []
        for _, f in self.processes:
            f.flush(); f.seek(0); logs.append(f.read())
        self.fail('Timeout\n'+'\n'.join(logs))

    def setup_services(self, mode='unix', extra_listener=False):
        coord = 'unix://'+str(self.root/'coordinator.sock') if mode != 'tcp' else port()
        self.coord = coord
        cmd = ['--listen', coord, '--lease-seconds', '2']
        self.extra = port() if extra_listener else None
        if self.extra: cmd += ['--listen', self.extra]
        self.cp = self.start('inference_service.coordinator', *cmd)
        self.client = EmbeddingClient(coord, token='client-test', adapter_token='adapter-test', cache=self.root/'cache', timeout=5)
        self.addCleanup(self.client.close)
        self.wait(lambda: self.client.health() == 'ok')
        self.endpoints = []
        self.aps = []
        for name in ('a','b'):
            endpoint = port() if mode == 'tcp' or mode == 'mixed' and name == 'b' else 'unix://'+str(self.root/f'{name}.sock')
            self.endpoints.append(endpoint)
            self.aps.append(self.start('inference_service.adapter', '--listen', endpoint, '--advertise', endpoint,
                '--coordinator', coord, '--factory', 'inference_service.testing_backend:create', '--model', name))
        self.wait(lambda: len([e for e in self.client.list_adapters().adapters if e.available]) == 2)
        return self.client

    def assert_output(self, client):
        response = client.embed(['a','b'], [protein()])[0]
        np.testing.assert_allclose(read_matrix(response), np.tile([.6,.8,0,1], (3,1)), rtol=1e-6)
        self.assertEqual([(b.start,b.end) for b in response.blocks], [(0,2),(2,4)])
        response = client.embed(['b','a'], [protein()])[0]
        np.testing.assert_allclose(read_matrix(response), np.tile([0,1,.6,.8], (3,1)), rtol=1e-6)
        self.assertTrue(all(p.cache_hit for p in response.profiles))

    def test_all_unix_no_tcp_and_permissions(self):
        c = self.setup_services()
        self.assert_output(c)
        for endpoint in [self.coord]+self.endpoints:
            self.assertEqual(stat.S_IMODE(net.socket_path(endpoint).stat().st_mode), 0o600)
        # Assert none of the participating processes owns an IPv4/IPv6 listening socket.
        for process, _ in self.processes:
            owned = set()
            for fd in Path(f'/proc/{process.pid}/fd').iterdir():
                try: owned.add(os.readlink(fd))
                except FileNotFoundError: pass
            for table in ('tcp','tcp6'):
                for line in Path(f'/proc/{process.pid}/net/{table}').read_text().splitlines()[1:]:
                    fields = line.split()
                    self.assertFalse(fields[3]=='0A' and f'socket:[{fields[9]}]' in owned)
        self.cp.terminate(); self.cp.wait(5)
        self.assertFalse(net.socket_path(self.coord).exists())

    def test_tcp_and_auth(self):
        c = self.setup_services('tcp')
        self.assert_output(c)
        with net.channel(self.coord) as ch:
            with self.assertRaises(grpc.RpcError) as caught:
                rpc.CoordinatorStub(ch).Health(pb.Empty(), metadata=(('x-token','wrong'),), timeout=2)
            self.assertEqual(caught.exception.code(), grpc.StatusCode.UNAUTHENTICATED)
            with self.assertRaises(grpc.RpcError):
                rpc.CoordinatorStub(ch).Register(pb.Registration(), metadata=(('x-token','client-test'),), timeout=2)
        with net.channel(self.endpoints[0]) as ch:
            with self.assertRaises(grpc.RpcError):
                rpc.AdapterStub(ch).Describe(pb.Empty(), timeout=2)

    def test_mixed_and_multiple_listeners(self):
        c = self.setup_services('mixed', extra_listener=True)
        self.assert_output(c)
        with EmbeddingClient(self.extra, token='client-test') as remote:
            self.assertEqual(remote.health(), 'ok')

    def test_validation_and_error_isolation(self):
        c = self.setup_services()
        for name in ('nan','missing','duplicate','dimension'):
            replies = list(c.embed_iter(['a'], [protein(name),protein()], timeout=3))
            self.assertTrue(replies[0].error)
            self.assertFalse(replies[1].error)
        a = read_matrix(c.embed(['a'], [protein('reverse')])[0])
        np.testing.assert_allclose(a, normalize(np.array([[1,4],[2,4],[3,4]],dtype=np.float32)))
        self.assertTrue((read_matrix(c.embed(['a','b'], [protein('zero')])[0]) == 0).all())
        for names in ([],['a','a']):
            with self.assertRaises(ValueError):
                c.embed(names, [protein()], timeout=3)

    def test_leases_restart_and_conflict(self):
        c = self.setup_services()
        with net.channel(self.endpoints[0]) as ch:
            d = rpc.AdapterStub(ch).Describe(pb.Empty(), timeout=2)
        with self.assertRaises(grpc.RpcError) as caught:
            c.stub.Register(pb.Registration(descriptor=d,endpoint=self.endpoints[0],instance='conflict'), timeout=2)
        self.assertEqual(caught.exception.code(), grpc.StatusCode.ALREADY_EXISTS)
        self.aps[0].terminate(); self.aps[0].wait(5)
        self.wait(lambda: any(e.descriptor.id=='a' and not e.available for e in c.list_adapters().adapters))
        with self.assertRaises(ValueError): c.embed(['a'], [protein()])
        # Restart the coordinator; the surviving adapter re-registers on its next heartbeat.
        self.cp.terminate(); self.cp.wait(5)
        self.cp = self.start('inference_service.coordinator','--listen',self.coord)
        self.wait(lambda: any(e.descriptor.id=='b' and e.available for e in c.list_adapters().adapters), timeout=25)

    def test_deadline_and_cancel(self):
        c = self.setup_services()
        endpoint = 'unix://'+str(self.root/'slow.sock')
        self.start('inference_service.adapter','--listen',endpoint,'--advertise',endpoint,'--coordinator',self.coord,
            '--factory','inference_service.testing_backend:create','--model','slow')
        self.wait(lambda: any(e.descriptor.id=='slow' and e.available for e in c.list_adapters().adapters))
        req = pb.EmbedRequest(adapters=['slow'], proteins=[protein()])
        with self.assertRaises(grpc.RpcError) as caught:
            c.embed(list(req.adapters), list(req.proteins), timeout=.1)
        self.assertEqual(caught.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        import threading
        cancel = threading.Event()
        timer = threading.Timer(.1, cancel.set)
        timer.start()
        try:
            with self.assertRaises(grpc.RpcError) as caught:
                c.embed(['slow'], [protein()], timeout=5, cancel=cancel)
            self.assertEqual(caught.exception.code(), grpc.StatusCode.CANCELLED)
        finally:
            timer.cancel()

    def test_socket_collision_and_unavailable(self):
        path = self.root/'occupied.sock'
        path.write_text('do not delete')
        server = grpc.server(ThreadPoolExecutor(max_workers=1))
        with self.assertRaises(FileExistsError): net.Listeners(server,['unix://'+str(path)])
        self.assertEqual(path.read_text(),'do not delete')
        with EmbeddingClient('unix://'+str(self.root/'missing.sock'),timeout=.1) as c:
            with self.assertRaises(grpc.RpcError): c.health()

    def test_cache_version_key(self):
        # Same input and dimensions but different weight version must miss the cache.
        c = self.setup_services()
        c.embed(['a'],[protein()])
        files = list((self.root/'cache').glob('*.npy'))
        self.assertEqual(len(files),1)
        self.aps[0].terminate(); self.aps[0].wait(5)
        self.wait(lambda: any(e.descriptor.id=='a' and not e.available for e in c.list_adapters().adapters))
        self.start('inference_service.adapter','--listen',self.endpoints[0], '--advertise',self.endpoints[0],
            '--coordinator',self.coord,'--factory','inference_service.testing_backend:create',
            '--model','a','--device','new-weights')
        self.wait(lambda: any(e.descriptor.id=='a' and e.available and e.descriptor.weights=='new-weights' for e in c.list_adapters().adapters))
        reply = c.embed(['a'],[protein()])[0]
        self.assertFalse(any(p.cache_hit for p in reply.profiles))
        self.assertEqual(len(list((self.root/'cache').glob('*.npy'))),2)

if __name__ == '__main__': unittest.main()
