"""Measure a candidate config's corpus against the live eval pool.

Usage: tune.py <gen_dir> [n_series]
Prints the four terrain statistics the round metric is sensitive to, next to
the Aug-11 pool snapshot they need to resemble.
"""
import importlib.util
import sys
import time
from pathlib import Path
import numpy as np

H = 64
POOL = {"flat_exact": 4.20, "integer": 69.35, "zero_heavy": 8.46, "snaive_med": 0.1997}
TARGET = {"flat_exact": (8, 12), "integer": (60, 72), "snaive_med": (0.10, 0.16)}

def run(repo, n=500, seed=12345):
    repo = Path(repo)
    spec = importlib.util.spec_from_file_location(f"g{abs(hash(str(repo)))}", repo / "generator.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    g = m.Generator(str(repo), seed=seed)
    for _ in g.generate(96):
        pass                                          # JIT + cache warm
    g = m.Generator(str(repo), seed=seed)
    t0 = time.perf_counter()
    rows = []
    for s in g.generate(n):
        rows.append(s)
        if len(rows) >= n:
            break
    wall = time.perf_counter() - t0
    fe = ig = zh = 0
    sn = []
    for s in rows:
        if s.size < H + 8:
            continue
        w = s[-H:]
        if np.ptp(w) == 0.0:
            fe += 1
        if np.allclose(s, np.rint(s)):
            ig += 1
        if (s == 0).mean() > 0.3:
            zh += 1
        sn.append(float(np.abs(np.diff(s)).mean()) / max(float(np.std(s)), 1e-12))
    N = len(sn)
    return dict(flat_exact=100*fe/N, integer=100*ig/N, zero_heavy=100*zh/N,
                snaive_med=float(np.median(sn)), ser_s=len(rows)/wall)

if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    r = run(sys.argv[1], n)
    print(f"{'stat':12} {'ours':>8} {'pool':>8} {'target':>14}")
    for k in ("flat_exact", "integer", "zero_heavy", "snaive_med"):
        t = TARGET.get(k)
        ts = f"{t[0]}-{t[1]}" if t else "—"
        mark = ""
        if t:
            mark = " OK" if t[0] <= r[k] <= t[1] else " <-- off"
        print(f"{k:12} {r[k]:8.2f} {POOL[k]:8.2f} {ts:>14}{mark}")
    print(f"{'ser/s':12} {r['ser_s']:8.0f}      (need >=903)")
