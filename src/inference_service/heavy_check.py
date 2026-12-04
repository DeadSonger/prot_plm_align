"""Heavy ESM demonstration: uncached GPU inference and startup accounting."""
import argparse
import json
import os
import platform
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import numpy as np
from .client import EmbeddingClient, protein_message
from .contracts import read_matrix, normalize
from . import transport as net
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc

def profiled_factory(model,device):
    import torch
    from . import model_backend
    metrics={}
    original=model_backend.state_digest
    def timed_digest(module):
        torch.cuda.synchronize()
        metrics['before_fingerprint_seconds']=time.perf_counter()-started
        t=time.perf_counter()
        result=original(module)
        metrics['fingerprint_seconds']=time.perf_counter()-t
        return result
    model_backend.state_digest=timed_digest
    started=time.perf_counter()
    try: backend=model_backend.create(model,device)
    finally:model_backend.state_digest=original
    torch.cuda.synchronize()
    module=backend.model._model
    metrics.update(factory_seconds=time.perf_counter()-started,
        parameter_count=sum(p.numel() for p in module.parameters()),
        parameter_bytes=sum(p.numel()*p.element_size() for p in module.parameters()),
        parameter_dtypes=sorted({str(p.dtype) for p in module.parameters()}),
        model_layers=module.num_layers,output_layers=list(backend.descriptor.layers),
        output_dimension=backend.descriptor.dimension,gpu=torch.cuda.get_device_name(0),
        gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        gpu_allocated_after_load=torch.cuda.memory_allocated(),gpu_reserved_after_load=torch.cuda.memory_reserved(),
        host_peak_rss_kib_after_load=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch=torch.__version__,cuda=torch.version.cuda,all_parameters_on_gpu=all(p.device.type=='cuda' for p in module.parameters()))
    Path(os.environ['PLM_STARTUP_REPORT']).write_text(json.dumps(metrics,indent=2))
    print('MODEL_LOADED '+json.dumps(metrics),flush=True)
    return backend

def stats(values):
    a=np.asarray(values)
    return dict(n=len(a),median_seconds=float(np.median(a)),p95_seconds=float(np.percentile(a,95)),
                min_seconds=float(a.min()),max_seconds=float(a.max()),mean_seconds=float(a.mean()))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default='esm2_t48_15B_UR50D')
    ap.add_argument('--inputs',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--warmup',type=int,default=5);ap.add_argument('--repeats',type=int,default=20)
    args=ap.parse_args()
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Choose empty output directory')
    from protein_repr.pdb_reader import PdbData
    proteins=[protein_message(PdbData(str(Path(args.inputs)/(name+'.pdb')),'A')) for name in ('1kvu','1vid')]
    children=[];logs=[]
    def launch(module,*argv):
        log=open(out/f'process-{len(children)}.log','w');logs.append(log)
        env=dict(os.environ,PLM_STARTUP_REPORT=str(out/'startup.json'))
        p=subprocess.Popen([sys.executable,'-u','-m',module,*argv],stdout=log,stderr=log,env=env)
        children.append(p)
    def rss(pid):
        return int(next(s for s in Path(f'/proc/{pid}/status').read_text().splitlines() if s.startswith('VmHWM:')).split()[1])
    with tempfile.TemporaryDirectory(prefix='plm-heavy-') as directory:
        coord='unix://'+directory+'/coordinator.sock';endpoint='unix://'+directory+'/adapter.sock'
        started=time.perf_counter()
        try:
            launch('inference_service.coordinator','--listen',coord)
            launch('inference_service.adapter','--listen',endpoint,'--advertise',endpoint,'--coordinator',coord,
                   '--factory','inference_service.heavy_check:profiled_factory','--model',args.model,'--device','cuda:0')
            with EmbeddingClient(coord,timeout=300,cache=False) as client:
                until=time.monotonic()+1200
                while True:
                    if any(p.poll() is not None for p in children):raise RuntimeError('Service exited; inspect logs')
                    try: ids=client.resolve([args.model]);break
                    except Exception:
                        if time.monotonic()>until:raise
                        time.sleep(1)
                startup_seconds=time.perf_counter()-started
                print(f'SERVICE_READY after {startup_seconds:.3f} s',flush=True)
                from google.protobuf.json_format import MessageToDict
                def request():
                    t=time.perf_counter()
                    replies=client.embed(ids,proteins)
                    arrays=[read_matrix(r).copy() for r in replies]
                    elapsed=time.perf_counter()-t
                    profiles=[[MessageToDict(p,preserving_proto_field_name=True) for p in r.profiles] for r in replies]
                    assert not any(p.cache_hit for r in replies for p in r.profiles)
                    return arrays,elapsed,profiles
                baseline,first,first_profiles=request()
                print(f'FIRST_REQUEST {first:.6f} s',flush=True)
                for _ in range(args.warmup):request()
                times=[];profiles=[];error=0.
                for i in range(args.repeats):
                    arrays,elapsed,metrics=request();times.append(elapsed);profiles.append(metrics)
                    for a,b in zip(arrays,baseline):
                        np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-6)
                        error=max(error,float(np.max(np.abs(a-b))))
                    if (i+1)%5==0:print(f'REPEATS {i+1}/{args.repeats}',flush=True)
                for i,a in enumerate(baseline):np.save(out/f'{i}-combined.npy',a)
                # Check public representation against an independent normalization of raw adapter output.
                with net.channel(endpoint) as channel:
                    raw=list(rpc.AdapterStub(channel).Encode(pb.EncodeRequest(proteins=proteins),timeout=300))
                raw_error=0.
                for i,(r,expected) in enumerate(zip(raw,baseline)):
                    a=read_matrix(r);np.save(out/f'{i}-raw.npy',a)
                    independent=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
                    np.testing.assert_allclose(independent,expected,rtol=2e-5,atol=2e-6)
                    raw_error=max(raw_error,float(np.max(np.abs(independent-expected))))
                import torch
                from protein_repr.protein_representation import ProteinRepresentation
                from algo.multiple_alignment import multiple_alignment
                reprs=[ProteinRepresentation(p.id,list(p.sequence),[(r.chain,r.number,r.insertion) for r in p.residues],
                    torch.from_numpy(a)) for p,a in zip(proteins,baseline)]
                alignment_times=[]
                for _ in range(10):
                    t=time.perf_counter();aligned=multiple_alignment(reprs);alignment_times.append(time.perf_counter()-t)
                report=dict(api='plm.catalog-direct.v1',date_moscow='2026-11-30',job=os.environ.get('SLURM_JOB_ID'),node=platform.node(),
                    model=MessageToDict(client.list_adapters().adapters[0].descriptor,preserving_proto_field_name=True),
                    startup=json.loads((out/'startup.json').read_text()),service_ready_seconds=startup_seconds,
                    first_request_seconds=first,first_profiles=first_profiles,warmup=args.warmup,
                    uncached_warm=stats(times),uncached_warm_samples_seconds=times,profiles=profiles,
                    repeat_max_abs_error=error,independent_normalization_max_abs_error=raw_error,
                    lengths=[len(p.sequence) for p in proteins],output_bytes=sum(a.nbytes for a in baseline),
                    alignment=stats(alignment_times),alignment_protein_order=[p.name for p in aligned.protos],
                    matched_columns=sum(len(c)==2 for c in aligned.align),pairs=[c for c in aligned.align if len(c)==2],
                    cache='disabled',transport='unix-only',coordinator_peak_rss_kib=rss(children[0].pid),
                    adapter_peak_rss_kib=rss(children[1].pid),client_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    measurement_location='all three processes on the allocated compute node; no WAN timing')
                (out/'report.json').write_text(json.dumps(report,indent=2))
                print('HEAVY_COMPLETE '+json.dumps(report['uncached_warm']),flush=True)
        finally:
            for p in reversed(children):
                if p.poll() is None:p.terminate()
            for p in children:
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            for log in logs:log.close()

if __name__=='__main__':main()
