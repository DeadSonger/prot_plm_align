"""Isolated acceptance run; starts and stops only its own child processes."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
from .client import EmbeddingClient, protein_message
from .contracts import read_matrix, align_matrix
from . import transport as net
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='esm2_t6_8M_UR50D')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('Choose an empty --out directory; existing results/cache must not be overwritten')
    from protein_repr.pdb_reader import PdbData
    inputs = [PdbData(str(Path(args.inputs)/(name+'.pdb')), 'A') for name in ('1kvu','1vid')]
    proteins = [protein_message(p) for p in inputs]
    children, logs = [], []
    def launch(module, *argv):
        log = open(out/f'process-{len(children)}.log', 'w')
        logs.append(log)
        proc = subprocess.Popen([sys.executable,'-u','-m',module,*argv],stdout=log,stderr=log)
        children.append(proc)
        return proc
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='plm-real-') as directory:
        coord = 'unix://'+directory+'/coordinator.sock'
        try:
            launch('inference_service.coordinator','--listen',coord)
            adapters = []
            for i, model in enumerate(args.models.split(',')):
                endpoint = 'unix://'+directory+f'/adapter-{i}.sock'
                launch('inference_service.adapter','--listen',endpoint,'--advertise',endpoint,
                    '--coordinator',coord,'--model',model,'--device',args.device)
                adapters.append((model,endpoint))
            with EmbeddingClient(coord, cache=out/'client_raw_cache',timeout=600) as client:
                until = time.monotonic()+900
                while True:
                    if any(p.poll() is not None for p in children):
                        raise RuntimeError('A service exited; see process logs')
                    try:
                        ids = client.resolve([name for name,_ in adapters])
                        break
                    except Exception:
                        if time.monotonic()>until: raise
                        time.sleep(1)
                startup_seconds = time.perf_counter()-started
                start = time.perf_counter()
                replies = client.embed(ids,proteins)
                cold_seconds = time.perf_counter()-start
                warm = []
                for _ in range(3):
                    start = time.perf_counter()
                    cached = client.embed(ids,proteins)
                    warm.append(time.perf_counter()-start)
                    for x,y in zip(replies,cached): np.testing.assert_array_equal(read_matrix(x),read_matrix(y))
                raw = [[] for _ in proteins]
                descriptors = []
                for name,endpoint in adapters:
                    with net.channel(endpoint) as ch:
                        stub = rpc.AdapterStub(ch)
                        d = stub.Describe(pb.Empty(),timeout=30)
                        descriptors.append(d)
                        values = list(stub.Encode(pb.EncodeRequest(proteins=proteins),timeout=600))
                    for i,(p,value) in enumerate(zip(proteins,values)):
                        a = align_matrix(value,p,d.dimension)
                        np.save(out/f'{i}-{name}-raw.npy',a)
                        raw[i].append(a)
                max_errors = []
                for i,reply in enumerate(replies):
                    expected = np.concatenate([a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12) for a in raw[i]],axis=1)
                    actual = read_matrix(reply)
                    np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=2e-6)
                    max_errors.append(float(np.max(np.abs(actual-expected))))
                    np.save(out/f'{i}-combined.npy',actual)
                from algo.multiple_alignment import multiple_alignment
                from algo.cosine import CosineComputer
                representations = client.representations(ids,inputs)
                start = time.perf_counter()
                computer = CosineComputer()
                aligned = multiple_alignment(representations, device=computer)
                alignment_seconds = time.perf_counter()-start
                from google.protobuf.json_format import MessageToDict
                report = dict(api='plm.catalog-direct.v1',transport='unix-only',models=[MessageToDict(d,preserving_proto_field_name=True) for d in descriptors],
                    lengths=[len(p.sequence) for p in proteins], startup_seconds=startup_seconds,
                    cold_request_seconds=cold_seconds,warm_cache_request_seconds=warm,
                    alignment_seconds=alignment_seconds, cosine_devices=sorted(computer.used_devices),max_abs_error=max_errors,
                    matched_columns=sum(len(c)==2 for c in aligned.align),
                    alignment_protein_order=[p.name for p in aligned.protos],
                    profiles=[[MessageToDict(p,preserving_proto_field_name=True) for p in r.profiles] for r in replies],
                    client_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    process_peak_rss_kib=[int(next(line for line in Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                        if line.startswith('VmHWM:')).split()[1]) for proc in children],
                    pairs=[c for c in aligned.align if len(c)==2])
                (out/'report.json').write_text(json.dumps(report,indent=2))
                print(json.dumps({k:v for k,v in report.items() if k not in ('pairs','models','profiles')},indent=2),flush=True)
        finally:
            for proc in reversed(children):
                if proc.poll() is None: proc.terminate()
            for proc in children:
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            for log in logs: log.close()

if __name__ == '__main__': main()
