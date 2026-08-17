"""Run each king's generator and measure the corpus it actually emits.

Focus: the properties the round metric geomean(WQL, MASE) is sensitive to —
flatness of the forecast window (drives quantile spread) and seasonal-naive
difficulty (drives the MASE denominator).
"""
import sys, time, importlib.util, json
from pathlib import Path
import numpy as np

H = 64          # cascade [training] horizon
CTX = 4096

def load(repo: Path, seed: int):
    spec = importlib.util.spec_from_file_location(f"gen_{repo.name}", repo / "generator.py")
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m.Generator(str(repo), seed=seed)

def measure(repo: Path, n=400, seed=12345):
    g = load(repo, seed)
    t0 = time.time(); rows = []; pts = 0
    for i, s in enumerate(g.generate(n)):
        rows.append(s); pts += s.size
        if len(rows) >= n: break
    wall = time.time() - t0

    flat_exact = flat_eps = integer = zero_heavy = 0
    snaive, ranges, lens = [], [], []
    for s in rows:
        lens.append(s.size)
        if s.size < H + 8: continue
        w = s[-H:]                                    # the forecast window
        p = float(np.ptp(w))
        ranges.append(p)
        scale = max(float(np.std(s)), 1e-12)
        if p == 0.0: flat_exact += 1
        if p <= 1e-6 * max(abs(float(np.mean(w))), 1.0): flat_eps += 1
        if np.allclose(s, np.rint(s)): integer += 1
        if float((s == 0).mean()) > 0.3: zero_heavy += 1
        d = np.abs(np.diff(s))                        # seasonal-naive (m=1) denominator
        snaive.append(float(d.mean()) / scale)
    N = len(ranges)
    return dict(
        repo=repo.name, n=len(rows), wall=wall,
        series_per_s=len(rows)/wall, pts_per_s=pts/wall,
        mean_len=float(np.mean(lens)),
        flat_exact=100*flat_exact/N, flat_eps=100*flat_eps/N,
        integer=100*integer/N, zero_heavy=100*zero_heavy/N,
        snaive_med=float(np.median(snaive)),
        snaive_p10=float(np.percentile(snaive,10)),
        near_zero_snaive=100*float(np.mean(np.array(snaive) < 0.01)),
    )

if __name__ == "__main__":
    out = [measure(Path(p)) for p in sys.argv[1:]]
    print(json.dumps(out, indent=1))
