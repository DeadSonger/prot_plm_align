"""Paired raw vs per-model row-L2 normalization experiment."""
import csv
import json
from pathlib import Path
import numpy as np
from .datasets import PROJECT_DIR
from .compare import DATASETS, EXPECTED, read, valid

METHODS = ["esm2_3b+prost_t5", "esm2_15b+prost_t5", "esm2_15b+prot_t5",
           "prot_t5+prost_t5", "esm2_650m+prost_t5", "esm_gearnet"]

def main():
    root = PROJECT_DIR / "results"
    out = root / "l2"
    rows, failures = [], {}
    for ds in DATASETS:
        for method in METHODS:
            raw = read(root/ds/(method+".jsonl"))
            normalized = read(out/ds/(method+".jsonl"))
            assert len(raw) == len(normalized) == EXPECTED[ds], (ds,method,len(normalized))
            for base in (root,out):
                path=base/ds/(method+".jsonl")
                assert sum(bool(line.strip()) for line in path.read_text().splitlines())==EXPECTED[ds], (path,"duplicate or missing rows")
            old, new = valid(raw), valid(normalized)
            assert set(old) == set(new), (ds,method,"successful cohorts differ",set(old)^set(new))
            assert all(r.get("normalization") == "row-l2" for r in normalized.values())
            failures[ds+"/"+method] = {k:r["error"] for k,r in normalized.items() if "error" in r}
            names=sorted(old)
            a=np.array([old[k]["recall"] for k in names])*100
            b=np.array([new[k]["recall"] for k in names])*100
            d=b-a
            for k in names:
                r=new[k]
                assert r["dim"]==old[k]["dim"] and r["lengths"]==old[k]["lengths"],(ds,method,k)
                assert 0<=r["hits"]<=r["n_ref"] and r["hits"]<=r["n_pred_core"],(ds,method,k)
                assert np.isclose(r["recall"],r["hits"]/r["n_ref"])
                assert np.isfinite(r["precision"]) and 0<=r["precision"]<=1
            rng=np.random.default_rng(20261122)
            draws=d[rng.integers(0,len(d),(2000,len(d)))].mean(axis=1)
            lo,hi=np.quantile(draws,[.025,.975])
            rows.append(dict(dataset=ds,method=method,n=len(names),excluded=len(raw)-len(names),
                raw_recall=a.mean(),l2_recall=b.mean(),delta_pp=d.mean(),ci_low=lo,ci_high=hi,
                raw_precision=100*np.mean([old[k]["precision"] for k in names]),
                l2_precision=100*np.mean([new[k]["precision"] for k in names]),
                improved=int((d>1e-9).sum()),unchanged=int((np.abs(d)<=1e-9).sum()),worse=int((d< -1e-9).sum())))
    with (out/"comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/"exclusions.json").write_text(json.dumps(failures,indent=2))
    lines=["# Per-model L2 normalization before concatenation","",
        "Each residue vector from each component is divided by max(L2 norm, 1e-12) in float32, then blocks are concatenated. Zero rows stay zero. No fitted weights, PCA or smoothing.",
        "The resulting cosine similarity is the equal-weight mean of component cosine similarities when all block norms exceed epsilon. Normalizing only after concatenation would not achieve this.",
        "ProtT5's last 16 layers are one 16384-dimensional block. GearNet normalizes its four 4352-dimensional variants separately, not their internal sequence/structure halves.",
        "Inference embeddings are reused from the float16 cache. Alignment uses the same algorithm and CPU settings; ESM-2 layer 33 is unchanged.",
        "Raw results are preserved in results/<dataset>; normalized results are in results/l2/<dataset>.",
        "For legacy PDB serialization keys, baseline_cache_map.json explicitly selects the original raw-run embedding arrays. This keeps geometry/preprocessing changes out of the normalization experiment. No inference or cache relabeling is allowed by this mapping.",
        "Each raw/L2 comparison uses exactly the same successful case IDs. Baseline exclusions are retained explicitly. GearNet has fewer eligible cases, so its absolute means should not be ranked against other rows without matching cohorts.",
        "Recall and core-restricted precision are macro averages in percent. Delta is in percentage points.",
        "95% intervals: paired bootstrap over cases, 2000 resamples, seed 20261122. Descriptive only: cases may share proteins/families.",""]
    for ds in DATASETS:
        lines += ["## "+ds,"","| Combination | n | Raw recall | L2 recall | Delta (pp) | 95% interval | Raw precision | L2 precision | Improved / equal / worse |",
                  "|---|---:|---:|---:|---:|---|---:|---:|---|"]
        for r in rows:
            if r["dataset"]!=ds:continue
            lines.append(f"| {r['method']} | {r['n']} | {r['raw_recall']:.2f} | {r['l2_recall']:.2f} | {r['delta_pp']:+.2f} | [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] | {r['raw_precision']:.2f} | {r['l2_precision']:.2f} | {r['improved']} / {r['unchanged']} / {r['worse']} |")
        lines += [""]
    # A separate common cohort supports absolute ranking across combinations.
    lines += ["## Common cohort across all six combinations","","| Dataset | Common n | Combination | Raw recall | L2 recall |","|---|---:|---|---:|---:|"]
    common_rows=[]
    for ds in DATASETS:
        raw={m:valid(read(root/ds/(m+".jsonl"))) for m in METHODS}
        new={m:valid(read(out/ds/(m+".jsonl"))) for m in METHODS}
        common=sorted(set.intersection(*(set(raw[m]) & set(new[m]) for m in METHODS)))
        for m in METHODS:
            a=100*np.mean([raw[m][k]["recall"] for k in common])
            b=100*np.mean([new[m][k]["recall"] for k in common])
            common_rows.append(dict(dataset=ds,method=m,n=len(common),raw_recall=a,l2_recall=b))
            lines.append(f"| {ds} | {len(common)} | {m} | {a:.2f} | {b:.2f} |")
    with (out/"common_cohort.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(common_rows[0]));w.writeheader();w.writerows(common_rows)
    report=PROJECT_DIR/"docs/NORMALIZATION_RESULTS.md"
    report.write_text("\n".join(lines)+"\n")
    (out/"comparison.md").write_text(report.read_text())
    (out/"validation.json").write_text(json.dumps({"passed":True,"comparisons":len(rows),"matched_success_ids":True},indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(15,9),layout="constrained")
    for ax,ds in zip(axes.flat,DATASETS):
        rr=[r for r in rows if r["dataset"]==ds]
        values=[r["delta_pp"] for r in rr]
        ax.barh([r["method"] for r in rr],values,color=["#238b61" if v>=0 else "#bd4343" for v in values])
        ax.axvline(0,color="#555",linewidth=.8);ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
        ax.set_title(ds);ax.set_xlabel("Recall change (percentage points)")
        ax.margins(x=.25)
        for i,r in enumerate(rr):
            ax.annotate(f"{r['delta_pp']:+.2f} (n={r['n']})",(r["delta_pp"],i),
                        xytext=(4 if r["delta_pp"]>=0 else -4,0),textcoords="offset points",
                        ha="left" if r["delta_pp"]>=0 else "right",va="center",fontsize=8)
    fig.suptitle("Per-model L2 normalization before concatenation vs raw concatenation\nPaired comparisons on identical cases; cached inference embeddings")
    fig.savefig(out/"comparison.png",dpi=160);plt.close(fig)
    for r in rows:print(r["dataset"],r["method"],r["n"],f"{r['raw_recall']:.2f} -> {r['l2_recall']:.2f} ({r['delta_pp']:+.2f})")
    print(report)

if __name__=="__main__":main()
