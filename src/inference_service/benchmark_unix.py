"""Controlled Unix gRPC overhead benchmark; no production API changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
from . import transport as net
from .client import EmbeddingClient, protein_message
from .contracts import align_matrix, matrix_message, normalize, validate_protein
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc

MODELS = ['esm2_t36_3B_UR50D', 'prost_t5']

def inputs(path):
    from protein_repr.pdb_reader import PdbData
    return [protein_message(PdbData(str(Path(path)/(name+'.pdb')), 'A')) for name in ('1kvu','1vid')]

class Replay:
    """Real raw matrices resident in RAM, without model or disk work in encode."""
    def __init__(self, name, device, source=None):
        source = Path(source or os.environ['PLM_REPLAY_SOURCE'])
        self.arrays = {n:np.load(source/f'{i}-{name}-raw.npy') for i,n in enumerate((338,213))}
        h = hashlib.sha256()
        for a in self.arrays.values(): h.update(a.tobytes())
        self.descriptor = pb.Descriptor(id='replay-'+name, name='replay-'+name,
            implementation='ram-replay-v1',weights=h.hexdigest(),dimension=next(iter(self.arrays.values())).shape[1],
            required_inputs=['sequence'],max_batch=1)

    def encode(self, p):
        return self.arrays[len(p.sequence)], p.residues, {}

def replay_factory(model, device): return Replay(model, device)

def summary(values):
    a = np.asarray(values)
    return dict(n=len(a),median_ms=float(np.median(a)),p95_ms=float(np.percentile(a,95)),
                p99_ms=float(np.percentile(a,99)),mean_ms=float(a.mean()),min_ms=float(a.min()),max_ms=float(a.max()))

def direct_combine(backends, proteins):
    result=[]
    for p in proteins:
        blocks=[]
        validate_protein(p)
        for backend in backends:
            a, residues, _ = backend.encode(p)
            if list(residues) != list(p.residues): raise ValueError('Unexpected mapping')
            if a.shape != (len(p.residues), backend.descriptor.dimension) or not np.isfinite(a).all():
                raise ValueError('Invalid raw matrix')
            blocks.append(normalize(a))
        result.append(np.concatenate(blocks,axis=1))
    return result

def verify(actual, expected):
    error=0.
    for a,b in zip(actual,expected):
        np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-6)
        error=max(error,float(np.max(np.abs(a-b))))
    return error

def direct_phase(args):
    from .model_backend import create
    import torch
    torch.set_num_threads(1)
    proteins=inputs(args.inputs)
    started=time.perf_counter()
    backends=[create(m,'cuda:0') for m in MODELS]
    load=time.perf_counter()-started
    reference=[np.load(Path(args.source)/f'{i}-combined.npy') for i in range(2)]
    for _ in range(args.warmup): direct_combine(backends,proteins)
    times=[]; error=0.
    for _ in range(args.real_n):
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        arrays=direct_combine(backends,proteins)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-start)/1e6)
        error=max(error,verify(arrays,reference))
    from google.protobuf.json_format import MessageToDict
    result=dict(summary=summary(times),samples_ms=times,max_abs_error=error,load_seconds=load,
        models=[MessageToDict(b.descriptor,preserving_proto_field_name=True) for b in backends],
        gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(args.out).write_text(json.dumps(result,indent=2))
    print('DIRECT_DONE '+json.dumps(result['summary']),flush=True)

class Services:
    def __init__(self, out, source, replay):
        self.out,self.source,self.replay=out,source,replay
        self.processes=[]; self.logs=[]; self.channels=[]
        self.tmp=tempfile.TemporaryDirectory(prefix='plm-bench-')
        self.endpoint='unix://'+self.tmp.name+'/coord.sock'
        self.adapter_endpoints=[]

    def start(self):
        env=dict(os.environ,PLM_REPLAY_SOURCE=str(self.source))
        def launch(module,*args):
            log=open(self.out/f'{"replay" if self.replay else "real"}-{len(self.processes)}.log','w')
            self.logs.append(log)
            p=subprocess.Popen([sys.executable,'-u','-m',module,*args],stdout=log,stderr=log,env=env)
            self.processes.append(p)
        launch('inference_service.coordinator','--listen',self.endpoint,'--no-cache')
        for i,m in enumerate(MODELS):
            endpoint='unix://'+self.tmp.name+f'/a{i}.sock'
            self.adapter_endpoints.append(endpoint)
            extras=['--factory','inference_service.benchmark_unix:replay_factory'] if self.replay else []
            launch('inference_service.adapter','--listen',endpoint,'--advertise',endpoint,
                '--coordinator',self.endpoint,'--model',m,'--device','cpu' if self.replay else 'cuda:0',*extras)
        self.client=EmbeddingClient(self.endpoint,timeout=120)
        names=['replay-'+m if self.replay else m for m in MODELS]
        until=time.monotonic()+900
        while True:
            if any(p.poll() is not None for p in self.processes): raise RuntimeError('Service exited; inspect logs')
            try:
                self.ids=self.client.resolve(names);break
            except Exception:
                if time.monotonic()>until: raise
                time.sleep(.5)
        self.stubs=[]
        for endpoint in self.adapter_endpoints:
            ch=net.channel(endpoint);self.channels.append(ch);self.stubs.append(rpc.AdapterStub(ch))
        self.descriptors=[s.Describe(pb.Empty(),timeout=10) for s in self.stubs]
        return self

    def stop(self):
        for ch in self.channels: ch.close()
        if hasattr(self,'client'): self.client.close()
        for p in reversed(self.processes):
            if p.poll() is None:p.terminate()
        for p in self.processes:
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for log in self.logs:log.close()
        self.tmp.cleanup()

def main(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output directory must be empty')
    source=Path(args.source).resolve()
    proteins=inputs(args.inputs)
    reference=[np.load(source/f'{i}-combined.npy') for i in range(2)]
    report=dict(node=platform.node(),job=os.environ.get('SLURM_JOB_ID'),python=sys.version,
        grpc=__import__('grpc').__version__,numpy=np.__version__,cpu_affinity=sorted(os.sched_getaffinity(0)),
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},
        lengths=[len(p.sequence) for p in proteins],warmup=args.warmup,
        raw_output_bytes=sum(a.nbytes for a in reference),request_bytes=pb.EncodeRequest(proteins=proteins).ByteSize(),
        normalization='per-block L2; float32',cache='disabled',models=MODELS,
        replay={},real={})
    # Direct real-model phases bracket RPC phase; weights never coexist across phases.
    def baseline(label):
        path=out/f'direct-{label}.json'
        with open(out/f'direct-{label}.log','w') as log:
            subprocess.run([sys.executable,'-u','-m','inference_service.benchmark_unix','--mode','direct',
                '--source',str(source),'--inputs',args.inputs,'--out',str(path),
                '--warmup',str(args.warmup),'--real-n',str(args.real_n)],stdout=log,stderr=log,check=True,timeout=1200)
        report['real']['direct_'+label]=json.loads(path.read_text())
        print('DIRECT_'+label.upper()+' '+json.dumps(report['real']['direct_'+label]['summary']),flush=True)
        (out/'report.json').write_text(json.dumps(report,indent=2))
    if not args.replay_only:baseline('before')

    services=Services(out,source,True)
    try:
        services.start()
        local=[Replay(m,'cpu',source) for m in MODELS]
        request=pb.EncodeRequest(proteins=proteins)
        def direct_raw(k):return [local[k].encode(p)[0].copy() for p in proteins]
        def rpc_raw(k):
            replies=list(services.stubs[k].Encode(request,timeout=30))
            return [align_matrix(r,p,services.descriptors[k].dimension) for r,p in zip(replies,proteins)]
        def direct_serialized(k):
            # Same protobuf generation/parse and validation as RPC, without transport.
            return [align_matrix(pb.Embedding.FromString(matrix_message(p,local[k].encode(p)[0]).SerializeToString()),
                p,local[k].descriptor.dimension) for p in proteins]
        def complete():
            replies=services.client.embed(services.ids,proteins)
            return [align_matrix(r,p,3584) for r,p in zip(replies,proteins)]
        operations={
            'health':lambda:services.client.health(),
            'esm_direct_copy':lambda:direct_raw(0),'esm_protobuf_local':lambda:direct_serialized(0),'esm_rpc':lambda:rpc_raw(0),
            'prost_direct_copy':lambda:direct_raw(1),'prost_protobuf_local':lambda:direct_serialized(1),'prost_rpc':lambda:rpc_raw(1),
            'combined_direct':lambda:direct_combine(local,proteins),'combined_rpc':complete}
        for _ in range(args.warmup):
            for f in operations.values():f()
        samples={name:[] for name in operations}
        errors={name:0. for name in operations if name!='health'}
        randomizer=random.Random(20261129)
        for i in range(args.replay_n):
            order=list(operations);randomizer.shuffle(order)
            for name in order:
                start=time.perf_counter_ns();result=operations[name]();elapsed=(time.perf_counter_ns()-start)/1e6
                samples[name].append(elapsed)
                if name!='health':
                    expected=reference if name.startswith('combined') else [local[0 if name.startswith('esm') else 1].encode(p)[0] for p in proteins]
                    errors[name]=max(errors[name],verify(result,expected))
        report['replay']={name:dict(summary=summary(times),samples_ms=times,max_abs_error=errors.get(name)) for name,times in samples.items()}
        # Paired differences from the same randomized measurement rounds.
        report['replay_paired_overhead']={label:dict(summary=summary(np.subtract(samples[rpcname],samples[directname])),
            samples_ms=np.subtract(samples[rpcname],samples[directname]).tolist()) for label,rpcname,directname in [
                ('esm_rpc_minus_direct_copy','esm_rpc','esm_direct_copy'),
                ('prost_rpc_minus_direct_copy','prost_rpc','prost_direct_copy'),
                ('combined_rpc_minus_direct','combined_rpc','combined_direct')]}
        print('REPLAY_DONE '+json.dumps({n:v['summary'] for n,v in report['replay'].items()}),flush=True)
    finally:services.stop()
    (out/'report.json').write_text(json.dumps(report,indent=2))

    if not args.replay_only:
        services=Services(out,source,False)
        try:
            services.start()
            for _ in range(args.warmup):services.client.embed(services.ids,proteins)
            samples=[];model_ms=[];error=0.
            for _ in range(args.real_n):
                start=time.perf_counter_ns()
                replies=services.client.embed(services.ids,proteins)
                arrays=[align_matrix(r,p,3584) for r,p in zip(replies,proteins)]
                samples.append((time.perf_counter_ns()-start)/1e6)
                model_ms.append(sum(profile.seconds*1000 for r in replies for profile in r.profiles))
                error=max(error,verify(arrays,reference))
                assert not any(profile.cache_hit for r in replies for profile in r.profiles)
            report['real']['rpc']=dict(summary=summary(samples),samples_ms=samples,backend_samples_ms=model_ms,
                non_backend_ms=summary(np.subtract(samples,model_ms)),max_abs_error=error)
            print('REAL_RPC_DONE '+json.dumps(report['real']['rpc']['summary']),flush=True)
        finally:services.stop()
        (out/'report.json').write_text(json.dumps(report,indent=2))
        baseline('after')
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('BENCHMARK_COMPLETE '+str(out),flush=True)

if __name__=='__main__':
    raise SystemExit('Historical aggregator benchmark: use source-snapshot.tar.gz from its results directory')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['all','direct'],default='all')
    ap.add_argument('--source',required=True);ap.add_argument('--inputs',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--warmup',type=int,default=10);ap.add_argument('--replay-n',type=int,default=200);ap.add_argument('--real-n',type=int,default=30)
    ap.add_argument('--replay-only',action='store_true')
    args=ap.parse_args()
    direct_phase(args) if args.mode=='direct' else main(args)
