"""Benchmark, step 2: data files for docs/figures/fig_benchmark.tex from results.json. run.py records memory in GiB
(2^30 bytes); the data files and the documents use GB (10^9 bytes), the unit of estimate_cost."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "..", "docs", "figures")
res = json.load(open(os.path.join(HERE, "results.json")))
for backend in ("numpy", "cupy"):
    rows = sorted((r for r in res.values() if r["backend"] == backend), key=lambda r: r["elements"])
    mem_key = "gpu_peak_gb" if backend == "cupy" else "peak_rss_gb"
    with open(os.path.join(FIG, "data", f"bench_{backend}.dat"), "w") as f:
        f.write("elements seconds memory\n")
        for r in rows:
            gb = r.get(mem_key, float("nan")) * 2 ** 30 / 1e9
            f.write(f"{r['elements']} {r['seconds_per_freq']:.4f} {gb:.4f}\n")
            print(backend, r["elements"], f"{r['seconds_per_freq']:.2f} s", f"{gb:.2f} GB")
