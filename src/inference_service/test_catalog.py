"""Additional direct-routing regression checks, with real service processes."""
import importlib.util
import sys
from unittest import mock
import grpc
import numpy as np
from . import test_v1
from .test_v1 import protein
from .client import EmbeddingClient
from .contracts import read_matrix
from .v1 import inference_pb2 as pb


class CatalogIntegration(test_v1.Integration):
    def test_parallel_dispatch_preserves_order_and_omits_unused_pdb(self):
        import threading
        c = self.setup_services()
        c.cache = None
        p = protein()
        p.pdb = b'not required by sequence adapters'
        c.parallel = False
        expected = read_matrix(c.embed(['b','a'], [p])[0]).copy()
        c.parallel = True
        barrier = threading.Barrier(2, timeout=3)
        original = c._adapter
        class CheckedStub:
            def __init__(self, stub): self.stub = stub
            def __getattr__(self, name): return getattr(self.stub, name)
            def Encode(self, request, **kwargs):
                assert not request.proteins[0].pdb
                barrier.wait()
                return self.stub.Encode(request, **kwargs)
        def checked(entry):
            stub, md = original(entry)
            return CheckedStub(stub), md
        with mock.patch.object(c, '_adapter', side_effect=checked):
            actual = c.embed(['b','a'], [p])[0]
        np.testing.assert_array_equal(read_matrix(actual), expected)
        self.assertEqual(p.pdb, b'not required by sequence adapters')
        self.assertEqual([b.descriptor.name for b in actual.blocks], ['b','a'])

    def test_catalog_only_and_inflight_independence(self):
        c = self.setup_services()
        catalog = c.list_adapters()
        self.assertEqual([e.endpoint for e in catalog.adapters], self.endpoints)
        self.assertTrue(all(e.instance for e in catalog.adapters))
        self.assertNotIn(b'adapter-test',catalog.SerializeToString())
        self.assertFalse(hasattr(c.stub,'Embed'))
        call = c._channel.unary_stream('/plm.v1.Coordinator/Embed',
            request_serializer=pb.EmbedRequest.SerializeToString,
            response_deserializer=pb.Embedding.FromString)
        with self.assertRaises(grpc.RpcError) as caught:
            list(call(pb.EmbedRequest(adapters=['a'],proteins=[protein()]),timeout=2))
        self.assertEqual(caught.exception.code(),grpc.StatusCode.UNIMPLEMENTED)
        stream = c.embed_iter(['a','b'],[protein('first'),protein('second')])
        first = next(stream)
        self.cp.terminate(); self.cp.wait(5)
        second = next(stream)
        np.testing.assert_array_equal(read_matrix(first),read_matrix(second))
        with self.assertRaises(StopIteration): next(stream)

    def test_direct_auth_and_descriptor_mismatch(self):
        c = self.setup_services('tcp')
        with EmbeddingClient(self.coord,token='client-test',adapter_token='wrong',timeout=2) as wrong:
            with self.assertRaises(grpc.RpcError) as caught:
                wrong.embed(['a'],[protein()])
            self.assertEqual(caught.exception.code(),grpc.StatusCode.UNAUTHENTICATED)
        catalog = c.list_adapters()
        catalog.adapters[0].descriptor.weights = 'wrong-version'
        class FakeCall:
            def result(self): return catalog
            def cancel(self): pass
        with mock.patch.object(c.stub,'ListAdapters') as listing:
            listing.future.return_value = FakeCall()
            with self.assertRaisesRegex(ValueError,'differs from catalog'):
                c.embed(['a'],[protein()])

    def test_unreachable_adapter_no_fallback(self):
        c = self.setup_services()
        self.aps[0].terminate(); self.aps[0].wait(5)
        with self.assertRaises(grpc.RpcError):
            c.embed(['a'],[protein()],timeout=.5)

    def test_rpc_client_does_not_import_models(self):
        import subprocess
        # Other suites may legitimately import torch in the test runner.
        subprocess.run([sys.executable, '-c',
            "import sys; import inference_service.client; "
            "assert not ({'torch', 'transformers', 'models_api'} & set(sys.modules))"],
            check=True)

    def test_explicit_endpoint_override(self):
        c = self.setup_services('tcp')
        catalog = c.list_adapters()
        original = catalog.adapters[0].endpoint
        catalog.adapters[0].endpoint = 'adapter.internal:12345'
        c.endpoint_overrides['adapter.internal:12345'] = original
        class FakeCall:
            def result(self): return catalog
            def cancel(self): pass
        with mock.patch.object(c.stub,'ListAdapters') as listing:
            listing.future.return_value = FakeCall()
            reply = c.embed(['a'],[protein()])[0]
        np.testing.assert_allclose(read_matrix(reply),np.tile([.6,.8],(3,1)),rtol=1e-6)

    def test_catalog_imports_no_compute_libraries(self):
        import subprocess
        subprocess.run([sys.executable,'-c',
            "import sys; import inference_service.coordinator; "
            "assert not ({'numpy','torch','transformers'} & set(sys.modules))"],check=True)
