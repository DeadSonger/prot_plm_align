"""Compare completed benchmark runs on matched cohorts, without hiding failures."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from .datasets import PROJECT_DIR, RIPC_CLASSES
from inference_service.presets import ARTICLE_PRESETS

DATASETS = ["ripc", "sisy-pairwise", "oxbench-pair", "sisy-multiple"]
EXPECTED = {"ripc": 23, "sisy-pairwise": 130, "oxbench-pair": 273, "sisy-multiple": 139}
METHODS = ARTICLE_PRESETS + ["esm2_15b+prot_t5", "esm2_650m", "esm2_650m+prost_t5", "nw"]

def read(path):
    if not path.exists():
        return {}
    return {r["name"]: r for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}

def valid(records):
    return {k: r for k, r in records.items() if "error" not in r and math.isfinite(r.get("recall", float("nan")))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=PROJECT_DIR / "results")
    ap.add_argument("--report", type=Path, default=PROJECT_DIR / "results" / "comparison.md")
    args = ap.parse_args()
    lines = ["# Domain alignment benchmark comparison", "",
             "Recall and precision are macro averages over cases (percent).",
             "Precision is restricted to residues covered by the reference; it is not full-alignment precision.",
             "ESM-2 uses layer 33. ProtT5 concatenates its last 16 hidden layers (16384 dimensions).",
             "The actual ESM-2 3B checkpoint has 2560 dimensions, unlike the 1280 shown in the article table.",
             "OXBench values here are not directly comparable to the article averages over more than 30000 pairs.",
             "Combinations concatenate raw embeddings without per-model normalization or reweighting.",
             "Embeddings cross gRPC as float16 and are converted to float32 for local alignment.",
             "SISY may contain merged chains and incomplete reference residue coverage.",
             "SISY-multiple here means all 139 REFAL XML files, not just the 105 entries in families.lst.",
             "RIPC here means the 23 reference pairs shipped in STRA_EVAL, not the 40-pair set described in the original paper.",
             "OXBench-pair is the mref_pair subset, not all pairwise projections of OXBench.", ""]
    if (args.results / "gearnet_downloads.json").exists():
        lines += ["ESM-GearNet uses the official dist, angle, dihedral and attr weights from https://zenodo.org/records/10034578; MD5 checks were verified locally and on the cluster.", "Its four 4352-dimensional outputs are concatenated (17408 dimensions). The TorchDrug ESM-1b truncation limit is lifted for ESM-2 so the complete input graph and sequence remain aligned.", ""]
    else:
        lines += ["ESM-GearNet was not run: official Zenodo downloads returned HTTP 403; no checkpoints were found in the searched WSL locations.", ""]
    lines += ["The additional 650M + ProstT5 control addresses the dimension mismatch in the article; it does not replace the true 3B run.", ""]
    lines += ["GearNet rejects structures without one CA node per residue. PDB parsing retries without RDKit proximity-bond inference when needed; coordinates remain unchanged. Non-A alternative conformers use the Bio.PDB-selected atoms with normalized flags and unchanged selected coordinates. Use Common recall to compare identical successful cases across models; full-cohort recall may use different case counts.", ""]
    flat = []
    plot_data = []
    failures = {}
    for dataset in DATASETS:
        records = {m: read(args.results/dataset/(m+".jsonl")) for m in METHODS}
        good = {m: valid(rs) for m, rs in records.items()}
        compared = [m for m in METHODS if good[m] and (m != "nw" or dataset != "sisy-multiple")]
        missing = [m for m in METHODS if not good[m]]
        common = set.intersection(*(set(good[m]) for m in compared)) if compared else set()
        lines += ["## "+dataset, "", f"Common successful cohort across compared methods: {len(common)} cases.",
                  "Methods without successful results: " + (", ".join(missing) or "none") + ".",
                  "NW is excluded from the SISY-multiple common cohort because it supports pairs only.", "",
                  "| Method | Status | Success | Errors/skips | Recall | Pooled recall | Core precision | Common recall |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            rs, ok = records[m], good[m]
            errors = {k: r.get("error", "non-finite recall") for k, r in rs.items() if k not in ok}
            failures[dataset+"/"+m] = errors
            n = len(ok)
            expected = 33 if m == "nw" and dataset == "sisy-multiple" else EXPECTED[dataset]
            status = "not run" if not rs else "incomplete" if len(rs) < expected else "finished"
            recall = 100*np.mean([r["recall"] for r in ok.values()]) if n else float("nan")
            nref = sum(r["n_ref"] for r in ok.values())
            pooled = 100*sum(r["hits"] for r in ok.values())/nref if nref else float("nan")
            precision = 100*np.mean([r["precision"] for r in ok.values()]) if n else float("nan")
            common_recall = 100*np.mean([ok[k]["recall"] for k in sorted(common)]) if common and m in compared else float("nan")
            def fmt(v):
                return f"{v:.2f}" if math.isfinite(v) else "--"
            lines.append(f"| {m} | {status} | {n} | {len(errors)} | {fmt(recall)} | {fmt(pooled)} | {fmt(precision)} | {fmt(common_recall)} |")
            flat.append(dict(dataset=dataset, method=m, status=status, success=n, failed=len(errors), recall=recall,
                             pooled_recall=pooled, precision=precision, common_n=len(common),
                             common_recall=common_recall))
        plot_data.append((dataset, len(common), [(m, 100*np.mean([good[m][k]["recall"] for k in sorted(common)])) for m in compared] if common else []))
        lines += ["", "### Paired differences from ProstT5", "",
                  "Paired bootstrap 95% intervals use 2000 case resamples, seed 20261122.",
                  "Intervals are descriptive: cases can share proteins and are not independent samples.", "",
                  "| Method | Matched cases | Recall difference (pp) | 95% interval |",
                  "|---|---:|---:|---:|"]
        for m in compared:
            if m == "prost_t5":
                continue
            names = sorted(set(good[m]) & set(good["prost_t5"]))
            if not names:
                continue
            d = np.array([100*(good[m][k]["recall"]-good["prost_t5"][k]["recall"]) for k in names])
            rng = np.random.default_rng(20261122)
            draws = d[rng.integers(0, len(d), (2000, len(d)))].mean(axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            lines.append(f"| {m} | {len(d)} | {d.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        if dataset == "ripc":
            lines += ["", "### RIPC classes (overlapping)", "", "| Method | R | I | P | C |", "|---|---:|---:|---:|---:|"]
            for m in METHODS:
                cells = []
                for c in "RIPC":
                    vals = [r["recall"] for k,r in good[m].items() if c in RIPC_CLASSES.get(k,"")]
                    cells.append(f"{100*np.mean(vals):.2f} (n={len(vals)})" if vals else "--")
                lines.append("| "+m+" | "+" | ".join(cells)+" |")
        lines.append("")
    audit = args.results / "embedding_scale_audit.json"
    if audit.exists():
        lines += ["## Embedding scale audit", "",
                  "Illustrative audit on the same two proteins of the first RIPC case; not a dataset-wide estimate.",
                  "| Protein | Model | Dimensions | Median residue norm | Finite |",
                  "|---|---|---:|---:|---|"]
        for r in json.loads(audit.read_text()):
            lines.append(f"| {r['protein']} | {r['model']} | {r['dimensions']} | {r['median_norm']:.2f} | {r['finite']} |")
        lines += ["", "Scaling one embedding block by a factor s multiplies its dot-product and squared-norm contributions by s squared.",
                  "The large scale difference can make the ProstT5 contribution negligible; a normalized concatenation would be a separate experiment.", ""]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines)+"\n")
    with (args.results/"comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    (args.results/"comparison_errors.json").write_text(json.dumps(failures, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    for ax, (dataset, n, values) in zip(axes.flat, plot_data):
        values = sorted(values, key=lambda x: x[1])
        names = [m for m,v in values]
        vals = [v for m,v in values]
        colors = ["#888888" if m == "nw" else "#2c9a72" if "+" in m else "#3979b7" for m in names]
        ax.barh(names, vals, color=colors)
        ax.set_xlim(0,100)
        ax.set_xlabel("Mean recall (%)")
        ax.set_title(f"{dataset}: matched n={n}")
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        for i, v in enumerate(vals):
            ax.text(v+.5,i,f"{v:.1f}",va="center",fontsize=8)
    fig.suptitle("Domain alignment: common successful cases per dataset\nLayer 33 for ESM-2; raw embedding concatenation", fontsize=13)
    fig.savefig(args.results/"comparison.png", dpi=160)
    plt.close(fig)
    print(args.report)

if __name__ == "__main__":
    main()
