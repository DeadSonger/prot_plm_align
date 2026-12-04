"""Compare coordinator RPC against direct adapter RPC, with equal output semantics."""
import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
import numpy as np
from google.protobuf.json_format import MessageToDict
from .benchmark_unix import Services, inputs, summary, verify, MODELS
from . import transport as net
from .contracts import align_matrix, normalize, validate_protein
from .v1 import inference_pb2 as pb, inference_pb2_grpc as rpc


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('Output directory must be empty')
    proteins = inputs(args.inputs)
    report = dict(job=os.environ.get('SLURM_JOB_ID'), node=platform.node(),
                  transport='Unix sockets on all edges', cache='disabled',
                  normalization='float32 row L2 per block, then concatenate',
                  comparison='one pair per timing; equal protein/model order; no inference retries',
                  warmup=args.warmup, phases={})
    rng = random.Random(20261201)
    for replay in (True, False):
        label = 'replay' if replay else 'real_gpu'
        phase_dir = out/label
        phase_dir.mkdir()
        services = Services(phase_dir, Path(args.source), replay)
        try:
            start = time.perf_counter()
            services.start()
            phase = dict(startup_seconds=time.perf_counter()-start,
                         descriptors=[MessageToDict(d, preserving_proto_field_name=True)
                                      for d in services.descriptors], cases={})
            for selection in ([0], [1], [0, 1]):
                name = '+'.join(MODELS[k] for k in selection)
                dim = sum(services.descriptors[k].dimension for k in selection)
                reference = [np.concatenate([normalize(np.load(Path(args.source)/f'{i}-{MODELS[k]}-raw.npy'))
                                            for k in selection], axis=1) for i in range(len(proteins))]

                def direct(fresh=False):
                    arrays, backend_ms = [], 0.
                    for p in proteins:
                        validate_protein(p)
                        blocks = []
                        for k in selection:
                            ch = net.channel(services.adapter_endpoints[k]) if fresh else None
                            stub = rpc.AdapterStub(ch) if fresh else services.stubs[k]
                            try:
                                replies = list(stub.Encode(pb.EncodeRequest(proteins=[p]), timeout=120))
                            finally:
                                if ch is not None: ch.close()
                            if len(replies) != 1:
                                raise AssertionError('Expected exactly one adapter response')
                            reply = replies[0]
                            blocks.append(normalize(align_matrix(reply, p, services.descriptors[k].dimension)))
                            backend_ms += sum(v.seconds*1000 for v in reply.profiles)
                            assert not any(v.cache_hit for v in reply.profiles)
                        arrays.append(np.concatenate(blocks, axis=1))
                    return arrays, backend_ms

                def aggregated():
                    replies = services.client.embed([services.ids[k] for k in selection], proteins)
                    assert len(replies) == len(proteins)
                    arrays = [align_matrix(r, p, dim) for r,p in zip(replies,proteins)]
                    for r in replies:
                        assert len(r.blocks) == len(selection)
                        offset = 0
                        for block,k in zip(r.blocks,selection):
                            assert block.descriptor == services.descriptors[k]
                            assert block.start == offset
                            offset += services.descriptors[k].dimension
                            assert block.end == offset
                        assert not any(v.cache_hit for v in r.profiles)
                    return arrays, sum(v.seconds*1000 for r in replies for v in r.profiles)

                operations = {'aggregator': aggregated, 'adapter_persistent': direct,
                              'adapter_fresh_channel': lambda: direct(True)}
                for _ in range(args.warmup):
                    for op in operations.values():
                        arrays,_ = op()
                        assert len(arrays) == len(reference)
                        verify(arrays, reference)
                samples = {k: [] for k in operations}
                backend = {k: [] for k in operations}
                errors = {k: 0. for k in operations}
                for _ in range(args.replay_n if replay else args.real_n):
                    order = list(operations)
                    rng.shuffle(order)
                    for k in order:
                        start = time.perf_counter_ns()
                        arrays, model_ms = operations[k]()
                        samples[k].append((time.perf_counter_ns()-start)/1e6)
                        backend[k].append(model_ms)
                        errors[k] = max(errors[k], verify(arrays, reference))
                case = {k: dict(summary=summary(samples[k]), samples_ms=samples[k],
                                backend_samples_ms=backend[k], max_abs_error=errors[k],
                                non_backend=summary(np.subtract(samples[k],backend[k])))
                        for k in operations}
                case['paired_overhead'] = {k: summary(np.subtract(samples['aggregator'],samples[k]))
                                          for k in operations if k != 'aggregator'}
                phase['cases'][name] = case
                report['phases'][label] = phase
                (out/'report.json').write_text(json.dumps(report,indent=2))
                print(label, name, json.dumps({k:case[k]['summary'] for k in operations}), flush=True)
        finally:
            services.stop()
    print('ROUTE_BENCHMARK_COMPLETE', flush=True)


if __name__ == '__main__':
    raise SystemExit('Historical aggregator benchmark: use source-snapshot.tar.gz from its results directory')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--replay-n', type=int, default=100)
    ap.add_argument('--real-n', type=int, default=30)
    run(ap.parse_args())
